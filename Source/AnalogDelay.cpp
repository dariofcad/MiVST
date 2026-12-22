#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

#include <array>
#include <cmath>
#include <vector>

using APVTS = juce::AudioProcessorValueTreeState;

namespace
{
enum class Param
{
    time, feedback, tone, drive, wow, hiss, mix, output, pingPong, count
};

inline juce::NormalisableRange<float> range (float lo, float hi, float centre)
{
    juce::NormalisableRange<float> r (lo, hi);
    r.setSkewForCentre (centre);
    return r;
}

// Soft asymmetric saturation: unity-ish gain at low level, tape/tube harmonics
// and natural compression as the signal gets hotter.
inline float analogSat (float x, float driveNorm) noexcept
{
    if (driveNorm <= 0.001f)
        return x;

    const float k = 1.0f + 4.0f * driveNorm;
    const float asym = x + 0.04f * x * x;
    return (std::tanh (asym * k) / k) * (1.0f + 0.25f * driveNorm);
}

// Catmull-Rom interpolation of a circular delay buffer for smooth pitch modulation.
float readDelay (const std::vector<float>& line, int writeIdx, float delaySamples) noexcept
{
    const int n = (int) line.size();
    const float pos = (float) writeIdx - delaySamples;
    const int i0 = (int) std::floor (pos);
    const float t = pos - (float) i0;

    auto at = [&] (int idx) -> float
    {
        idx %= n;
        if (idx < 0) idx += n;
        return line[(size_t) idx];
    };

    const float y0 = at (i0 - 1);
    const float y1 = at (i0);
    const float y2 = at (i0 + 1);
    const float y3 = at (i0 + 2);

    const float a = -0.5f * y0 + 1.5f * y1 - 1.5f * y2 + 0.5f * y3;
    const float b = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
    const float c = -0.5f * y0 + 0.5f * y2;
    return ((a * t + b) * t + c) * t + y1;
}
} // namespace

class AnalogDelay : public juce::AudioProcessor
{
public:
    AnalogDelay()
        : AudioProcessor (BusesProperties()
              .withInput ("Input", juce::AudioChannelSet::stereo(), true)
              .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
          params (*this, nullptr, "AnalogDelay", createLayout())
    {
    }

    static APVTS::ParameterLayout createLayout()
    {
        APVTS::ParameterLayout layout;
        auto addFloat = [&layout] (const char* id, const char* name,
                                   float lo, float hi, float centre, float def)
        {
            layout.add (std::make_unique<juce::AudioParameterFloat> (
                juce::ParameterID { id, 1 }, name, range (lo, hi, centre), def));
        };

        addFloat ("time",     "Tiempo",         10.0f, 1500.0f, 250.0f, 350.0f);
        addFloat ("feedback", "Realimentación",  0.0f,   95.0f,  55.0f,  45.0f);
        addFloat ("tone",     "Tono",          800.0f, 16000.0f, 3500.0f, 6500.0f);
        addFloat ("drive",    "Calor",           0.0f,  100.0f,  30.0f,  30.0f);
        addFloat ("wow",      "Wow / Flutter",   0.0f,  100.0f,  25.0f,  25.0f);
        addFloat ("hiss",     "Ruido cinta",     0.0f,  100.0f,  15.0f,  10.0f);
        addFloat ("mix",      "Mezcla",          0.0f,  100.0f,  35.0f,  35.0f);
        addFloat ("output",   "Salida",        -24.0f,    6.0f,   0.0f,   0.0f);

        layout.add (std::make_unique<juce::AudioParameterBool> (
            juce::ParameterID { "pingpong", 1 }, "Ping-Pong", false));
        return layout;
    }

    float value (const juce::String& id) const
    {
        return params.getRawParameterValue (id)->load();
    }

    void prepareToPlay (double sampleRate, int blockSize) override
    {
        const auto sr = (float) sampleRate;
        const int maxSamples = juce::jmax (64, (int) std::ceil (sr * 2.2f) + 8);
        for (auto& line : delayLines)
            line.assign ((size_t) maxSamples, 0.0f);

        writePos = 0;
        wowPhase = { 0.0f, 0.37f };
        flutterPhase = { 0.0f, 0.61f };
        drift = { 0.0f, 0.0f };
        driftTarget = { 0.0f, 0.0f };

        for (int i = 0; i < (int) Param::pingPong; ++i)
            smooth[(size_t) i].reset (sr, 0.02);

        smooth[(size_t) Param::time].setCurrentAndTargetValue (value ("time"));
        smooth[(size_t) Param::feedback].setCurrentAndTargetValue (value ("feedback"));
        smooth[(size_t) Param::tone].setCurrentAndTargetValue (value ("tone"));
        smooth[(size_t) Param::drive].setCurrentAndTargetValue (value ("drive"));
        smooth[(size_t) Param::wow].setCurrentAndTargetValue (value ("wow"));
        smooth[(size_t) Param::hiss].setCurrentAndTargetValue (value ("hiss"));
        smooth[(size_t) Param::mix].setCurrentAndTargetValue (value ("mix"));
        smooth[(size_t) Param::output].setCurrentAndTargetValue (value ("output"));

        juce::dsp::ProcessSpec spec { sampleRate, (juce::uint32) juce::jmax (1, blockSize), 1 };
        for (int ch = 0; ch < 2; ++ch)
        {
            hp[ch].prepare (spec);
            hp[ch].setType (juce::dsp::StateVariableTPTFilterType::highpass);
            hp[ch].setCutoffFrequency (65.0f);

            lp[ch].prepare (spec);
            lp[ch].setType (juce::dsp::StateVariableTPTFilterType::lowpass);
            lp[ch].setCutoffFrequency (6500.0f);

            bump[ch].prepare (spec);
            bump[ch].setType (juce::dsp::StateVariableTPTFilterType::bandpass);
            bump[ch].setCutoffFrequency (105.0f);
        }
    }

    void releaseResources() override
    {
        for (auto& line : delayLines)
            line.clear();
    }

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        return l.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && l.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        const int n = buffer.getNumSamples();
        const float sr = (float) getSampleRate();
        const int lineLen = (int) delayLines[0].size();
        if (lineLen <= 1 || sr <= 0.0f)
            return;

        auto& sTime = smooth[(size_t) Param::time];
        auto& sFb = smooth[(size_t) Param::feedback];
        auto& sTone = smooth[(size_t) Param::tone];
        auto& sDrive = smooth[(size_t) Param::drive];
        auto& sWow = smooth[(size_t) Param::wow];
        auto& sHiss = smooth[(size_t) Param::hiss];
        auto& sMix = smooth[(size_t) Param::mix];
        auto& sOut = smooth[(size_t) Param::output];

        sTime.setTargetValue (value ("time"));
        sFb.setTargetValue (value ("feedback"));
        sTone.setTargetValue (value ("tone"));
        sDrive.setTargetValue (value ("drive"));
        sWow.setTargetValue (value ("wow"));
        sHiss.setTargetValue (value ("hiss"));
        sMix.setTargetValue (value ("mix"));
        sOut.setTargetValue (value ("output"));

        const bool pingPong = value ("pingpong") > 0.5f;
        const float* in[2] = { buffer.getReadPointer (0), buffer.getReadPointer (1) };
        float* out[2] = { buffer.getWritePointer (0), buffer.getWritePointer (1) };

        constexpr float twoPi = 6.28318530718f;
        constexpr float wowHz = 0.43f;
        constexpr float flutterHz = 6.7f;

        float wet[2] = {};
        float dry[2] = {};

        for (int i = 0; i < n; ++i)
        {
            const float timeMs = sTime.getNextValue();
            const float fb = sFb.getNextValue() * 0.01f;
            const float tone = sTone.getNextValue();
            const float drive = sDrive.getNextValue() * 0.01f;
            const float wowAmt = sWow.getNextValue() * 0.01f;
            const float hissAmt = sHiss.getNextValue() * 0.01f;
            const float mix = sMix.getNextValue() * 0.01f;
            const float outGain = juce::Decibels::decibelsToGain (sOut.getNextValue());

            for (int ch = 0; ch < 2; ++ch)
            {
                hp[ch].setCutoffFrequency (65.0f);
                lp[ch].setCutoffFrequency (tone);

                // Wow: slow tape speed drift + flutter: fast mechanical wobble.
                wowPhase[ch] += wowHz / sr;
                if (wowPhase[ch] >= 1.0f) wowPhase[ch] -= 1.0f;
                flutterPhase[ch] += flutterHz / sr;
                if (flutterPhase[ch] >= 1.0f) flutterPhase[ch] -= 1.0f;

                if ((i & 4095) == 0)
                    driftTarget[ch] = (noise.nextFloat() * 2.0f - 1.0f) * 0.0008f * wowAmt;
                drift[ch] += 0.0003f * (driftTarget[ch] - drift[ch]);

                const float mod = wowAmt * (0.0040f * std::sin (twoPi * wowPhase[ch])
                                          + 0.00035f * std::sin (twoPi * flutterPhase[ch]))
                                + drift[ch];
                const float delaySec = juce::jlimit (0.001f, 2.0f, timeMs * 0.001f + mod);
                const float delaySamples = juce::jmin (delaySec * sr, (float) (lineLen - 4));

                wet[ch] = readDelay (delayLines[ch], writePos, delaySamples);
                dry[ch] = analogSat (in[ch][i], drive);
            }

            for (int ch = 0; ch < 2; ++ch)
            {
                const int src = pingPong ? (1 - ch) : ch;
                float loop = wet[src];

                // Each repeat loses lows and highs, picks up a subtle head bump,
                // gets gently saturated and collects a trace of tape hiss.
                loop = hp[ch].processSample (0, loop);
                loop = lp[ch].processSample (0, loop);
                loop += 0.15f * bump[ch].processSample (0, loop);
                loop = std::tanh (loop * (1.0f + 1.2f * drive));
                loop *= fb;
                loop += (noise.nextFloat() * 2.0f - 1.0f) * 0.0006f * hissAmt;

                delayLines[ch][(size_t) writePos] = loop + dry[ch];
            }

            writePos = (writePos + 1) % lineLen;

            const float dryGain = std::cos (mix * 0.5f * 3.14159265f);
            const float wetGain = std::sin (mix * 0.5f * 3.14159265f);
            for (int ch = 0; ch < 2; ++ch)
                out[ch][i] = (dry[ch] * dryGain + wet[ch] * wetGain) * outGain;
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Analog Delay"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 4.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& data) override
    {
        if (auto xml = params.copyState().createXml())
            copyXmlToBinary (*xml, data);
    }

    void setStateInformation (const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary (data, size))
            if (xml->hasTagName (params.state.getType()))
                params.replaceState (juce::ValueTree::fromXml (*xml));
    }

    APVTS params;

private:
    std::vector<float> delayLines[2];
    int writePos = 0;
    std::array<float, 2> wowPhase {}, flutterPhase {}, drift {}, driftTarget {};
    std::array<juce::SmoothedValue<float>, (size_t) Param::pingPong> smooth;
    juce::dsp::StateVariableTPTFilter<float> hp[2], lp[2], bump[2];
    juce::Random noise;
};

struct Knob : public juce::Component
{
    Knob (APVTS& state, const juce::String& id, const juce::String& name, const juce::String& suffix)
    {
        label.setText (name, juce::dontSendNotification);
        label.setJustificationType (juce::Justification::centred);
        label.setColour (juce::Label::textColourId, juce::Colour (0xffe6d5b8));

        slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
        slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 86, 20);
        slider.setTextValueSuffix (suffix);
        slider.setColour (juce::Slider::rotarySliderFillColourId, juce::Colour (0xffe0a045));
        slider.setColour (juce::Slider::rotarySliderOutlineColourId, juce::Colour (0xff4a3b2c));
        slider.setColour (juce::Slider::textBoxTextColourId, juce::Colour (0xffd8c3a0));
        slider.setColour (juce::Slider::textBoxBackgroundColourId, juce::Colour (0xff17120e));
        slider.setColour (juce::Slider::textBoxOutlineColourId, juce::Colour (0xff4a3b2c));

        addAndMakeVisible (label);
        addAndMakeVisible (slider);
        attachment = std::make_unique<APVTS::SliderAttachment> (state, id, slider);
    }

    void resized() override
    {
        auto area = getLocalBounds();
        label.setBounds (area.removeFromTop (22));
        slider.setBounds (area);
    }

    juce::Label label;
    juce::Slider slider;
    std::unique_ptr<APVTS::SliderAttachment> attachment;
};

class TapeDisplay : public juce::Component, private juce::Timer
{
public:
    explicit TapeDisplay (AnalogDelay& p) : proc (p)
    {
        startTimerHz (30);
    }

    void paint (juce::Graphics& g) override
    {
        auto area = getLocalBounds().reduced (6);
        g.setColour (juce::Colour (0xff120e0b));
        g.fillRoundedRectangle (area.toFloat(), 6.0f);
        g.setColour (juce::Colour (0xff4a3b2c));
        g.drawRoundedRectangle (area.toFloat(), 6.0f, 1.0f);

        const float fb = proc.value ("feedback") * 0.01f;
        const float time = proc.value ("time");
        const bool pingPong = proc.value ("pingpong") > 0.5f;

        g.setColour (juce::Colour (0xffe0a045));
        g.setFont (juce::FontOptions (12.0f, juce::Font::bold));
        g.drawText (juce::String (time, 0) + " ms", area.removeFromLeft (90),
                    juce::Justification::centredLeft);

        g.setColour (juce::Colour (0xffb39870));
        g.drawText (pingPong ? "PING-PONG" : "ESTÉREO", area.removeFromRight (110),
                    juce::Justification::centredRight);

        constexpr int dots = 10;
        const int dotW = area.getWidth() / dots;
        const float period = juce::jmax (60.0f, time);
        const float phase = std::fmod ((float) juce::Time::getMillisecondCounter(), period) / period;

        for (int d = 0; d < dots; ++d)
        {
            const float decay = std::pow (fb, (float) d);
            const float hit = juce::jlimit (0.0f, 1.0f, 1.0f - std::abs (phase - (float) d / dots) * dots * 0.9f);
            const float glow = decay * (0.45f + 0.55f * hit);
            const auto box = area.removeFromLeft (dotW).reduced (3, 18).toFloat();

            g.setColour (juce::Colour (0xffe0a045).withAlpha (0.12f + 0.88f * glow));
            g.fillEllipse (box);
        }
    }

private:
    void timerCallback() override { repaint(); }
    AnalogDelay& proc;
};

class AnalogDelayEditor : public juce::AudioProcessorEditor
{
public:
    explicit AnalogDelayEditor (AnalogDelay& p) : AudioProcessorEditor (p), proc (p)
    {
        const struct { const char* id; const char* name; const char* suffix; }
            defs[] = {
                { "time",     "Tiempo",          " ms" },
                { "feedback", "Realimentación",  " %" },
                { "tone",     "Tono",            " Hz" },
                { "drive",    "Calor",           " %" },
                { "wow",      "Wow / Flutter",   " %" },
                { "hiss",     "Ruido cinta",     " %" },
                { "mix",      "Mezcla",          " %" },
                { "output",   "Salida",          " dB" }
            };

        for (auto& d : defs)
            addAndMakeVisible (knobs.add (new Knob (p.params, d.id, d.name, d.suffix)));

        addAndMakeVisible (display);
        pingPong.setButtonText ("Ping-Pong estéreo");
        pingPong.setColour (juce::ToggleButton::textColourId, juce::Colour (0xffe6d5b8));
        pingPong.setColour (juce::ToggleButton::tickColourId, juce::Colour (0xffe0a045));
        pingPong.setColour (juce::ToggleButton::tickDisabledColourId, juce::Colour (0xff6b5845));
        addAndMakeVisible (pingPong);
        ppAttachment = std::make_unique<APVTS::ButtonAttachment> (p.params, "pingpong", pingPong);

        setSize (860, 500);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff1e1916));
        g.setColour (juce::Colour (0xff2b231d));
        g.fillRoundedRectangle (getLocalBounds().reduced (8).toFloat(), 10.0f);
        g.setColour (juce::Colour (0xff4a3b2c));
        g.drawRoundedRectangle (getLocalBounds().reduced (8).toFloat(), 10.0f, 1.0f);

        auto head = getLocalBounds().reduced (20).removeFromTop (56);
        g.setColour (juce::Colour (0xffe0a045));
        g.setFont (juce::FontOptions (22.0f, juce::Font::bold));
        g.drawText ("ANALOG DELAY", head.removeFromLeft (260),
                    juce::Justification::centredLeft);
        g.setColour (juce::Colour (0xff9e876a));
        g.setFont (juce::FontOptions (11.0f));
        g.drawText ("TAPE ECHO  ·  dariofcad", head, juce::Justification::centredRight);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (20);
        area.removeFromTop (56);
        display.setBounds (area.removeFromTop (66));
        area.removeFromTop (12);

        auto bottom = area.removeFromBottom (44);
        pingPong.setBounds (bottom.removeFromLeft (180));

        const int colW = area.getWidth() / 4;
        const int rowH = area.getHeight() / 2;
        for (int i = 0; i < 8; ++i)
        {
            const int row = i / 4, col = i % 4;
            knobs[i]->setBounds (area.getX() + col * colW, area.getY() + row * rowH, colW, rowH);
        }
    }

private:
    AnalogDelay& proc;
    TapeDisplay display { proc };
    juce::OwnedArray<Knob> knobs;
    juce::ToggleButton pingPong;
    std::unique_ptr<APVTS::ButtonAttachment> ppAttachment;
};

juce::AudioProcessorEditor* AnalogDelay::createEditor()
{
    return new AnalogDelayEditor (*this);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new AnalogDelay();
}
