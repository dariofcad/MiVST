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

    bool isBusesLayoutSupported (const BusesLayout&) const override
    {
        return true; // AU reports wildcard channel config (-1/-2), so Logic lists it on mono tracks too
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        juce::AudioBuffer<float> stereo;
        auto* audio = &buffer;
        if (buffer.getNumChannels() != 2)
        {
            stereo.setSize (2, buffer.getNumSamples());
            for (int ch = 0; ch < 2; ++ch)
                stereo.copyFrom (ch, 0, buffer,
                                 juce::jmin (ch, buffer.getNumChannels() - 1), 0,
                                 buffer.getNumSamples());
            audio = &stereo;
        }
        const int n = audio->getNumSamples();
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
        const float* in[2] = { audio->getReadPointer (0), audio->getReadPointer (1) };
        float* out[2] = { audio->getWritePointer (0), audio->getWritePointer (1) };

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

        if (audio != &buffer)
        {
            for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
            {
                if (buffer.getNumChannels() == 1)
                {
                    auto* mono = buffer.getWritePointer (0);
                    for (int s = 0; s < n; ++s)
                        mono[s] = 0.5f * (out[0][s] + out[1][s]);
                }
                else
                    buffer.copyFrom (ch, 0, *audio, juce::jmin (ch, 1), 0, n);
            }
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

struct Fader : public juce::Component, private juce::Timer
{
    Fader (APVTS& state, const juce::String& id, const juce::String& name,
           const juce::String& valueSuffix, int valueDecimals)
        : suffix (valueSuffix), decimals (valueDecimals)
    {
        startTimerHz (15);
        label.setText (name, juce::dontSendNotification);
        label.setJustificationType (juce::Justification::centredLeft);
        label.setColour (juce::Label::textColourId, juce::Colour (0xffe6d5b8));
        label.setFont (juce::FontOptions (8.0f));

        value.setJustificationType (juce::Justification::centredRight);
        value.setColour (juce::Label::textColourId, juce::Colour (0xffe0a045));
        value.setFont (juce::FontOptions (8.0f, juce::Font::bold));

        slider.setSliderStyle (juce::Slider::LinearHorizontal);
        slider.setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
        slider.setColour (juce::Slider::trackColourId, juce::Colour (0xff4a3b2c));
        slider.setColour (juce::Slider::thumbColourId, juce::Colour (0xffe0a045));
        slider.setColour (juce::Slider::backgroundColourId, juce::Colour (0xff17120e));
        slider.onValueChange = [this] { updateText(); };

        addAndMakeVisible (label);
        addAndMakeVisible (slider);
        addAndMakeVisible (value);
        attachment = std::make_unique<APVTS::SliderAttachment> (state, id, slider);
        updateText();
    }

    void resized() override
    {
        auto area = getLocalBounds();
        label.setBounds (area.removeFromLeft (64));
        value.setBounds (area.removeFromRight (62));
        slider.setBounds (area.reduced (2, 3));
    }

    void timerCallback() override { updateText(); }

    void updateText()
    {
        value.setText (juce::String (slider.getValue(), decimals) + suffix, juce::dontSendNotification);
    }

    juce::String suffix;
    int decimals;
    juce::Label label, value;
    juce::Slider slider;
    std::unique_ptr<APVTS::SliderAttachment> attachment;
};

class LedMeter : public juce::Component, private juce::Timer
{
public:
    explicit LedMeter (AnalogDelay& p) : proc (p)
    {
        startTimerHz (30);
    }

    void paint (juce::Graphics& g) override
    {
        const auto box = getLocalBounds().toFloat();
        g.setColour (juce::Colour (0xff110d0a));
        g.fillRoundedRectangle (box, 3.0f);

        constexpr int leds = 28;
        const float pad = 3.0f, gap = 1.5f;
        const float w = (box.getWidth() - 2.0f * pad - (leds - 1) * gap) / (float) leds;
        const float h = box.getHeight() - 4.0f;

        const float db = proc.outputLevel.load();
        peakDb = juce::jmax (db, peakDb - 0.07f);
        const int peakIdx = juce::jlimit (0, leds - 1,
            juce::roundToInt (juce::jmap (peakDb, -30.0f, 3.0f, 0.0f, (float) (leds - 1))));

        for (int i = 0; i < leds; ++i)
        {
            const float ledDb = juce::jmap ((float) i, 0.0f, (float) (leds - 1), -30.0f, 3.0f);
            const auto colour = i < 18 ? juce::Colour (0xff62d05a)
                              : i < 24 ? juce::Colour (0xffe8b93a)
                                       : juce::Colour (0xffe04838);
            const bool lit = db >= ledDb;
            const bool peak = i == peakIdx && peakDb > -29.0f;

            g.setColour (colour.withAlpha (lit || peak ? 1.0f : 0.10f));
            g.fillRect (pad + i * (w + gap), 2.0f, w, h);
            if (peak)
            {
                g.setColour (colour.brighter (0.4f));
                g.fillRect (pad + i * (w + gap), 2.0f, w, h);
            }
        }
    }

private:
    void timerCallback() override { repaint(); }
    AnalogDelay& proc;
    float peakDb = -60.0f;
};

class AnalogDelayEditor : public juce::AudioProcessorEditor
{
public:
    explicit AnalogDelayEditor (AnalogDelay& p) : AudioProcessorEditor (p), proc (p)
    {
        const struct { const char* id; const char* name; const char* suffix; int decimals; }
            defs[] = {
                { "time",     "Tiempo",  " ms", 0 },
                { "feedback", "Realim.", " %",  0 },
                { "tone",     "Tono",    " Hz", 0 },
                { "drive",    "Calor",   " %",  0 },
                { "wow",      "Wow",     " %",  0 },
                { "hiss",     "Ruido",   " %",  0 },
                { "mix",      "Mezcla",  " %",  0 },
                { "output",   "Salida",  " dB", 1 }
            };

        for (auto& d : defs)
            addAndMakeVisible (faders.add (new Fader (p.params, d.id, d.name, d.suffix, d.decimals)));

        addAndMakeVisible (meter);
        pingPong.setButtonText ("Ping-Pong");
        pingPong.setColour (juce::ToggleButton::textColourId, juce::Colour (0xffe6d5b8));
        pingPong.setColour (juce::ToggleButton::tickColourId, juce::Colour (0xffe0a045));
        pingPong.setColour (juce::ToggleButton::tickDisabledColourId, juce::Colour (0xff6b5845));
        addAndMakeVisible (pingPong);
        ppAttachment = std::make_unique<APVTS::ButtonAttachment> (p.params, "pingpong", pingPong);

        setSize (330, 195);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff1e1916));
        g.setColour (juce::Colour (0xff2b231d));
        g.fillRoundedRectangle (getLocalBounds().reduced (4).toFloat(), 6.0f);
        g.setColour (juce::Colour (0xff4a3b2c));
        g.drawRoundedRectangle (getLocalBounds().reduced (4).toFloat(), 6.0f, 1.0f);

        auto head = getLocalBounds().reduced (6).removeFromTop (16);
        g.setColour (juce::Colour (0xffe0a045));
        g.setFont (juce::FontOptions (10.0f, juce::Font::bold));
        g.drawText ("ANALOG DELAY", head.removeFromLeft (120),
                    juce::Justification::centredLeft);
        g.setColour (juce::Colour (0xff9e876a));
        g.setFont (juce::FontOptions (8.0f));
        g.drawText (juce::String (proc.value ("time"), 0) + " ms  ·  dariofcad", head,
                    juce::Justification::centredRight);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (6);
        area.removeFromTop (16);
        area.removeFromTop (3);
        meter.setBounds (area.removeFromTop (14));
        area.removeFromTop (3);
        pingPong.setBounds (area.removeFromTop (15).removeFromLeft (100));
        area.removeFromTop (3);

        const int rowH = area.getHeight() / 8;
        for (int i = 0; i < 8; ++i)
            faders[i]->setBounds (area.removeFromTop (rowH));
    }

private:
    AnalogDelay& proc;
    LedMeter meter { proc };
    juce::OwnedArray<Fader> faders;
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
