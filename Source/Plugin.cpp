#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

using APVTS = juce::AudioProcessorValueTreeState;

constexpr int numBands = 5, fftOrder = 11, fftSize = 1 << fftOrder;
constexpr float crossFreqs[] = { 120.0f, 500.0f, 2000.0f, 6000.0f };

struct Def { const char* id; const char* name; float lo, hi, centre, def; };
const Def bandDefs[] = {
    { "g",  "Ganancia", -18.0f, 18.0f, 0.0f, 0.0f },
    { "t",  "Umbral",   -60.0f, 0.0f, -30.0f, -18.0f },
    { "r",  "Ratio",    1.0f, 20.0f, 4.0f, 3.0f },
    { "a",  "Ataque ms", 0.1f, 200.0f, 20.0f, 10.0f },
    { "re", "Release ms", 10.0f, 1000.0f, 150.0f, 120.0f },
    { "m",  "Makeup",   0.0f, 24.0f, 12.0f, 0.0f } };

class MiniEQ : public juce::AudioProcessor
{
public:
    MiniEQ()
        : AudioProcessor (BusesProperties()
              .withInput ("Input", juce::AudioChannelSet::stereo(), true)
              .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
          params (*this, nullptr, "MultiEQ", createLayout()) {}

    static APVTS::ParameterLayout createLayout()
    {
        APVTS::ParameterLayout layout;
        auto add = [&layout] (juce::String id, juce::String name, const Def& d)
        {
            juce::NormalisableRange<float> range (d.lo, d.hi, 0.1f);
            range.setSkewForCentre (d.centre == 0.0f ? (d.lo + d.hi) * 0.5f : d.centre);
            layout.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { id, 1 }, name, range, d.def));
        };
        add ("in", "Entrada", { "", "", -24.0f, 24.0f, 0.0f, 0.0f });
        add ("out", "Salida", { "", "", -24.0f, 24.0f, 0.0f, 0.0f });
        for (int b = 0; b < numBands; ++b)
        {
            const juce::String n (b + 1);
            for (auto& d : bandDefs)
                add (d.id + juce::String (b), "B" + n + " " + d.name, d);
            layout.add (std::make_unique<juce::AudioParameterBool> (
                juce::ParameterID { "on" + juce::String (b), 1 }, "B" + n + " Comp", false));
        }
        return layout;
    }

    float value (const juce::String& id) const { return params.getRawParameterValue (id)->load(); }

    void prepareToPlay (double sampleRate, int blockSize) override
    {
        juce::dsp::ProcessSpec spec { sampleRate, (juce::uint32) blockSize, 2 };
        for (int i = 0; i < 4; ++i)
        {
            split[i].prepare (spec);
            split[i].setCutoffFrequency (crossFreqs[i]);
        }
        for (int i = 0; i < 3; ++i)
        {
            allpass[i].prepare (spec);
            allpass[i].setType (juce::dsp::LinkwitzRileyFilterType::allpass);
            allpass[i].setCutoffFrequency (crossFreqs[i + 1]);
        }
        inGain.reset (sampleRate, 0.02);
        outGain.reset (sampleRate, 0.02);
        for (auto& g : bandGain) g.reset (sampleRate, 0.02);
        for (auto& e : envelope) e = 0.0f;
        fifoPos = 0;
    }

    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout&) const override
    {
        return true; // AU reports wildcard channel config (-1/-2), so Logic lists it on mono tracks too
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        const auto sr = (float) getSampleRate();
        auto dbToGain = [] (float db) { return juce::Decibels::decibelsToGain (db); };

        inGain.setTargetValue (dbToGain (value ("in")));
        outGain.setTargetValue (dbToGain (value ("out")));

        float thr[numBands], slope[numBands], att[numBands], rel[numBands], makeup[numBands];
        float peak[numBands] = {}, reduction[numBands] = {};
        bool on[numBands];
        for (int b = 0; b < numBands; ++b)
        {
            const juce::String n (b);
            bandGain[b].setTargetValue (dbToGain (value ("g" + n)));
            on[b] = value ("on" + n) > 0.5f;
            thr[b] = value ("t" + n);
            slope[b] = 1.0f - 1.0f / value ("r" + n);
            att[b] = std::exp (-1000.0f / (value ("a" + n) * sr));
            rel[b] = std::exp (-1000.0f / (value ("re" + n) * sr));
            makeup[b] = dbToGain (value ("m" + n));
        }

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
        auto* left = audio->getWritePointer (0);
        auto* right = audio->getWritePointer (1);

        for (int s = 0; s < n; ++s)
        {
            const float in = inGain.getNextValue();
            float x[2] = { left[s] * in, right[s] * in };
            float band[numBands][2];

            for (int ch = 0; ch < 2; ++ch)
            {
                float rest = x[ch];
                for (int i = 0; i < 4; ++i)
                    split[i].processSample (ch, rest, band[i][ch], rest);
                band[4][ch] = rest;
            }

            for (int b = 0; b < numBands; ++b)
            {
                float g = bandGain[b].getNextValue();
                const float level = g * juce::jmax (std::abs (band[b][0]), std::abs (band[b][1]));
                const float coeff = level > envelope[b] ? att[b] : rel[b];
                envelope[b] = level + coeff * (envelope[b] - level);

                if (on[b])
                {
                    const float over = juce::Decibels::gainToDecibels (envelope[b]) - thr[b];
                    const float gr = over > 0.0f ? over * slope[b] : 0.0f;
                    reduction[b] = juce::jmax (reduction[b], gr);
                    g *= dbToGain (-gr) * makeup[b];
                }
                band[b][0] *= g;
                band[b][1] *= g;
                peak[b] = juce::jmax (peak[b], std::abs (band[b][0]), std::abs (band[b][1]));
            }

            const float out = outGain.getNextValue();
            for (int ch = 0; ch < 2; ++ch)
            {
                float sum = band[0][ch];
                for (int i = 0; i < 3; ++i)
                    sum = allpass[i].processSample (ch, sum) + band[i + 1][ch];
                x[ch] = (sum + band[4][ch]) * out;
            }
            left[s] = x[0];
            right[s] = x[1];

            fifo[(size_t) fifoPos] = 0.5f * (x[0] + x[1]);
            if (++fifoPos == fftSize)
            {
                fifoPos = 0;
                if (! frameReady.load())
                {
                    std::copy (fifo.begin(), fifo.end(), frame.begin());
                    frameReady.store (true);
                }
            }
        }

        if (audio != &buffer)
        {
            for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
            {
                if (buffer.getNumChannels() == 1)
                {
                    auto* mono = buffer.getWritePointer (0);
                    for (int s = 0; s < n; ++s)
                        mono[s] = 0.5f * (left[s] + right[s]);
                }
                else
                    buffer.copyFrom (ch, 0, *audio, juce::jmin (ch, 1), 0, n);
            }
        }

        for (int b = 0; b < numBands; ++b)
        {
            levels[b].store (juce::Decibels::gainToDecibels (peak[b]));
            reductions[b].store (reduction[b]);
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "MiniEQ"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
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
    std::atomic<float> levels[numBands] {}, reductions[numBands] {};
    std::array<float, fftSize> frame {};
    std::atomic<bool> frameReady { false };

private:
    juce::dsp::LinkwitzRileyFilter<float> split[4], allpass[3];
    juce::SmoothedValue<float> inGain, outGain, bandGain[numBands];
    float envelope[numBands] {};
    std::array<float, fftSize> fifo {};
    int fifoPos = 0;
};

struct Knob : public juce::Component
{
    Knob (APVTS& state, const juce::String& id, const juce::String& name)
    {
        label.setText (name, juce::dontSendNotification);
        label.setJustificationType (juce::Justification::centred);
        slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
        slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 60, 16);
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

class MiniEQEditor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit MiniEQEditor (MiniEQ& p) : AudioProcessorEditor (p), proc (p)
    {
        for (int b = 0; b < numBands; ++b)
        {
            for (auto& d : bandDefs)
                addAndMakeVisible (knobs.add (new Knob (p.params, d.id + juce::String (b), d.name)));
            toggles[b].setButtonText ("Compresor");
            addAndMakeVisible (toggles[b]);
            switches[b] = std::make_unique<APVTS::ButtonAttachment> (p.params, "on" + juce::String (b), toggles[b]);
        }
        addAndMakeVisible (knobs.add (new Knob (p.params, "in", "Entrada")));
        addAndMakeVisible (knobs.add (new Knob (p.params, "out", "Salida")));
        curve.fill (-90.0f);
        for (auto& s : shown) s = -90.0f;
        setSize (900, 640);
        startTimerHz (30);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff1c2027));
        g.setColour (juce::Colour (0xff0e1116));
        g.fillRect (graph);

        auto xFor = [this] (float f) { return (float) graph.getX() + (float) graph.getWidth() * std::log (f / 20.0f) / std::log (1000.0f); };
        auto yFor = [this] (float db) { return juce::jmap (juce::jlimit (-90.0f, 0.0f, db), -90.0f, 0.0f, (float) graph.getBottom(), (float) graph.getY()); };
        const char* names[] = { "Graves", "Medio-graves", "Medios", "Medio-agudos", "Agudos" };

        for (int b = 0; b < numBands; ++b)
        {
            const float x0 = xFor (b == 0 ? 20.0f : crossFreqs[b - 1]);
            const float x1 = xFor (b == numBands - 1 ? 20000.0f : crossFreqs[b]);
            g.setColour (juce::Colour::fromHSV (b * 0.17f, 0.7f, 0.9f, 0.25f));
            g.fillRect (juce::Rectangle<float>::leftTopRightBottom (x0 + 1.0f, yFor (shown[b]), x1 - 1.0f, (float) graph.getBottom()));
            g.setColour (juce::Colours::white);
            g.drawText (names[b], (int) x0, graph.getY() + 4, (int) (x1 - x0), 16, juce::Justification::centred);
            g.setColour (juce::Colours::orangered);
            g.drawText ("GR " + juce::String (proc.reductions[b].load(), 1) + " dB", (int) x0, graph.getY() + 20, (int) (x1 - x0), 16, juce::Justification::centred);

            const float gain = proc.value ("g" + juce::String (b));
            const float y = (float) graph.getCentreY() - gain / 18.0f * (float) graph.getHeight() * 0.4f;
            g.setColour (juce::Colours::yellow);
            g.drawLine (x0, y, x1, y, 2.0f);
        }

        juce::Path path;
        for (int i = 0; i < points; ++i)
        {
            const float x = (float) graph.getX() + (float) graph.getWidth() * i / (points - 1.0f);
            if (i == 0) path.startNewSubPath (x, yFor (curve[(size_t) i]));
            else path.lineTo (x, yFor (curve[(size_t) i]));
        }
        g.setColour (juce::Colours::cyan);
        g.strokePath (path, juce::PathStrokeType (1.5f));
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (10);
        graph = area.removeFromTop (230);
        area.removeFromTop (10);
        auto side = area.removeFromRight (90);
        knobs[numBands * 6]->setBounds (side.removeFromTop (120));
        side.removeFromTop (20);
        knobs[numBands * 6 + 1]->setBounds (side.removeFromTop (120));

        const int width = area.getWidth() / numBands;
        for (int b = 0; b < numBands; ++b)
        {
            auto column = area.removeFromLeft (width).reduced (2, 0);
            toggles[b].setBounds (column.removeFromTop (24));
            for (int row = 0; row < 3; ++row)
            {
                auto line = column.removeFromTop (120);
                knobs[b * 6 + row * 2]->setBounds (line.removeFromLeft (line.getWidth() / 2));
                knobs[b * 6 + row * 2 + 1]->setBounds (line);
            }
        }
    }

private:
    static constexpr int points = 256;

    void timerCallback() override
    {
        for (auto& v : curve) v = juce::jmax (-90.0f, v - 2.0f);

        if (proc.frameReady.load())
        {
            std::array<float, fftSize * 2> data {};
            std::copy (proc.frame.begin(), proc.frame.end(), data.begin());
            proc.frameReady.store (false);
            window.multiplyWithWindowingTable (data.data(), (size_t) fftSize);
            fft.performFrequencyOnlyForwardTransform (data.data());

            const double sr = proc.getSampleRate() > 0 ? proc.getSampleRate() : 44100.0;
            for (int i = 0; i < points; ++i)
            {
                const double f = 20.0 * std::pow (1000.0, i / (points - 1.0));
                const int bin = juce::jlimit (0, fftSize / 2, juce::roundToInt (f * fftSize / sr));
                const float db = juce::Decibels::gainToDecibels (data[(size_t) bin] * 4.0f / fftSize, -90.0f);
                curve[(size_t) i] = juce::jmax (curve[(size_t) i], db);
            }
        }

        for (int b = 0; b < numBands; ++b)
            shown[b] = juce::jmax (proc.levels[b].load(), shown[b] - 1.5f);
        repaint (graph);
    }

    MiniEQ& proc;
    juce::OwnedArray<Knob> knobs;
    juce::ToggleButton toggles[numBands];
    std::unique_ptr<APVTS::ButtonAttachment> switches[numBands];
    juce::Rectangle<int> graph;
    std::array<float, points> curve {};
    float shown[numBands] {};
    juce::dsp::FFT fft { fftOrder };
    juce::dsp::WindowingFunction<float> window { (size_t) fftSize, juce::dsp::WindowingFunction<float>::hann };
};

juce::AudioProcessorEditor* MiniEQ::createEditor() { return new MiniEQEditor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new MiniEQ(); }
