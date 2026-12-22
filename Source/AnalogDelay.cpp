#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

#include <array>
#include <atomic>
#include <cmath>
#include <vector>

using APVTS = juce::AudioProcessorValueTreeState;

namespace
{
enum class Param
{
    time, feedback, tone, drive, wow, hiss, mix, output, pingPong, count
};

inline juce::NormalisableRange<float> range (float lo, float hi)
{
    return { lo, hi };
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
                                   float lo, float hi, float def)
        {
            layout.add (std::make_unique<juce::AudioParameterFloat> (
                juce::ParameterID { id, 1 }, name, range (lo, hi), def));
        };

        addFloat ("time",     "Tiempo",         10.0f, 1500.0f, 350.0f);
        addFloat ("feedback", "Realimentación",  0.0f,   95.0f,  45.0f);
        addFloat ("tone",     "Tono",          800.0f, 16000.0f, 6500.0f);
        addFloat ("drive",    "Calor",           0.0f,  100.0f,  30.0f);
        addFloat ("wow",      "Wow / Flutter",   0.0f,  100.0f,  25.0f);
        addFloat ("hiss",     "Ruido cinta",     0.0f,  100.0f,  10.0f);
        addFloat ("mix",      "Mezcla",          0.0f,  100.0f,  35.0f);
        addFloat ("output",   "Salida",        -24.0f,    6.0f,   0.0f);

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
        float sumSq = 0.0f;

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

            sumSq += 0.5f * (out[0][i] * out[0][i] + out[1][i] * out[1][i]);
        }

        // VU ballistics: fast attack (~15 ms), slow return (~250 ms).
        const float rms = std::sqrt (sumSq / (float) n);
        const float coeff = std::exp (-1.0f / ((rms > levelEnv ? 0.015f : 0.25f) * sr));
        levelEnv = rms + coeff * (levelEnv - rms);
        outputLevel.store (juce::Decibels::gainToDecibels (levelEnv, -60.0f));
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
    std::atomic<float> outputLevel { -60.0f };

private:
    std::vector<float> delayLines[2];
    int writePos = 0;
    float levelEnv = 0.0f;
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
        slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 68, 16);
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
        label.setBounds (area.removeFromTop (16));
        slider.setBounds (area);
    }

    juce::Label label;
    juce::Slider slider;
    std::unique_ptr<APVTS::SliderAttachment> attachment;
};

class VuMeter : public juce::Component, private juce::Timer
{
public:
    explicit VuMeter (AnalogDelay& p) : proc (p)
    {
        startTimerHz (30);
    }

    void paint (juce::Graphics& g) override
    {
        const auto box = getLocalBounds().toFloat();
        g.setColour (juce::Colour (0xff0f0c09));
        g.fillRoundedRectangle (box, 6.0f);

        const auto face = box.reduced (3.0f);
        g.setColour (juce::Colour (0xfff0e2c4));
        g.fillRoundedRectangle (face, 4.0f);
        g.setColour (juce::Colour (0xff4a3b2c));
        g.drawRoundedRectangle (face, 4.0f, 1.0f);

        const float cx = face.getCentreX();
        const float pivotY = face.getBottom() - 3.0f;
        const float radius = face.getHeight() * 1.6f;

        auto angleFor = [] (float db)
        {
            return juce::jmap (juce::jlimit (-20.0f, 3.0f, db), -20.0f, 3.0f, -0.88f, 0.88f);
        };
        auto pointFor = [&] (float a, float r)
        {
            return juce::Point<float> (cx + r * std::sin (a), pivotY - r * std::cos (a));
        };

        // Scale arc and red overload zone
        juce::Path scale, redZone;
        for (int i = 0; i <= 46; ++i)
        {
            const float db = juce::jmap ((float) i, 0.0f, 46.0f, -20.0f, 3.0f);
            const auto pt = pointFor (angleFor (db), radius);
            if (i == 0) scale.startNewSubPath (pt);
            else scale.lineTo (pt);
            if (db >= 0.0f)
            {
                if (redZone.isEmpty()) redZone.startNewSubPath (pt);
                else redZone.lineTo (pt);
            }
        }
        g.setColour (juce::Colour (0xff3b2f22));
        g.strokePath (scale, juce::PathStrokeType (1.0f));
        g.setColour (juce::Colour (0xffc22f22));
        g.strokePath (redZone, juce::PathStrokeType (2.2f));

        const float marks[] = { -20, -10, -7, -5, -3, 0, 1, 2, 3 };
        g.setFont (juce::FontOptions (7.5f, juce::Font::bold));
        for (float db : marks)
        {
            const float a = angleFor (db);
            const bool red = db >= 0.0f;
            g.setColour (red ? juce::Colour (0xffc22f22) : juce::Colour (0xff3b2f22));
            g.drawLine (juce::Line<float> (pointFor (a, radius), pointFor (a, radius - 6.0f)), 1.0f);

            if (db == -20 || db == -10 || db == -5 || db == 0 || db == 3)
            {
                const auto lp = pointFor (a, radius - 16.0f);
                g.drawText (juce::String (db, 0), lp.getX() - 11.0f, lp.getY() - 5.0f,
                            22.0f, 10.0f, juce::Justification::centred);
            }
        }

        g.setColour (juce::Colour (0xff3b2f22));
        g.setFont (juce::FontOptions (9.0f, juce::Font::bold));
        g.drawText ("VU", cx - 16.0f, pivotY - 24.0f, 32.0f, 12.0f, juce::Justification::centred);

        g.setFont (juce::FontOptions (8.0f));
        g.drawText (juce::String (proc.value ("time"), 0) + " ms",
                    face.getX() + 8.0f, face.getY() + 4.0f, 76.0f, 12.0f, juce::Justification::left);
        g.drawText (proc.value ("pingpong") > 0.5f ? "PING-PONG" : "ESTÉREO",
                    face.getRight() - 84.0f, face.getY() + 4.0f, 76.0f, 12.0f, juce::Justification::right);

        // Needle with mechanical inertia
        needleDb += 0.22f * (juce::jlimit (-26.0f, 4.0f, proc.outputLevel.load()) - needleDb);
        const float a = angleFor (needleDb);
        const auto tip = pointFor (a, radius - 2.0f);
        const auto tail = pointFor (a, -6.0f);

        g.setColour (juce::Colour (0x40000000));
        g.drawLine (juce::Line<float> (tail.translated (1.0f, 1.0f), tip.translated (1.0f, 1.0f)), 1.8f);
        g.setColour (juce::Colour (0xff1a1510));
        g.drawLine (juce::Line<float> (tail, tip), 1.3f);
        g.setColour (juce::Colour (0xff8a6f4c));
        g.fillEllipse (cx - 3.5f, pivotY - 3.5f, 7.0f, 7.0f);
        g.setColour (juce::Colour (0xff2b2118));
        g.fillEllipse (cx - 1.8f, pivotY - 1.8f, 3.6f, 3.6f);
    }

private:
    void timerCallback() override { repaint(); }
    AnalogDelay& proc;
    float needleDb = -26.0f;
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

        addAndMakeVisible (meter);
        pingPong.setButtonText ("Ping-Pong estéreo");
        pingPong.setColour (juce::ToggleButton::textColourId, juce::Colour (0xffe6d5b8));
        pingPong.setColour (juce::ToggleButton::tickColourId, juce::Colour (0xffe0a045));
        pingPong.setColour (juce::ToggleButton::tickDisabledColourId, juce::Colour (0xff6b5845));
        addAndMakeVisible (pingPong);
        ppAttachment = std::make_unique<APVTS::ButtonAttachment> (p.params, "pingpong", pingPong);

        setSize (660, 390);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff1e1916));
        g.setColour (juce::Colour (0xff2b231d));
        g.fillRoundedRectangle (getLocalBounds().reduced (6).toFloat(), 8.0f);
        g.setColour (juce::Colour (0xff4a3b2c));
        g.drawRoundedRectangle (getLocalBounds().reduced (6).toFloat(), 8.0f, 1.0f);

        auto head = getLocalBounds().reduced (12).removeFromTop (36);
        g.setColour (juce::Colour (0xffe0a045));
        g.setFont (juce::FontOptions (16.0f, juce::Font::bold));
        g.drawText ("ANALOG DELAY", head.removeFromLeft (200),
                    juce::Justification::centredLeft);
        g.setColour (juce::Colour (0xff9e876a));
        g.setFont (juce::FontOptions (9.0f));
        g.drawText ("TAPE ECHO  ·  dariofcad", head, juce::Justification::centredRight);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (12);
        area.removeFromTop (36);
        area.removeFromTop (4);
        meter.setBounds (area.removeFromTop (78));
        area.removeFromTop (8);

        auto bottom = area.removeFromBottom (26);
        pingPong.setBounds (bottom.removeFromLeft (160));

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
    VuMeter meter { proc };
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
