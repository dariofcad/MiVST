#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

using APVTS = juce::AudioProcessorValueTreeState;

class MiniEQ : public juce::AudioProcessor
{
public:
    MiniEQ()
        : AudioProcessor (BusesProperties()
              .withInput ("Input", juce::AudioChannelSet::stereo(), true)
              .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
          params (*this, nullptr, "MiniEQ", createLayout()) {}

    static APVTS::ParameterLayout createLayout()
    {
        APVTS::ParameterLayout layout;
        auto add = [&layout] (const char* id, const char* name)
        {
            layout.add (std::make_unique<juce::AudioParameterFloat> (
                juce::ParameterID { id, 1 }, name,
                juce::NormalisableRange<float> (-12.0f, 12.0f, 0.1f), 0.0f));
        };
        add ("low", "Graves");
        add ("mid", "Medios");
        add ("high", "Agudos");
        return layout;
    }

    void prepareToPlay (double sampleRate, int blockSize) override
    {
        rate = sampleRate;
        update();
        juce::dsp::ProcessSpec spec { sampleRate, (juce::uint32) blockSize, 2 };
        low.prepare (spec);
        mid.prepare (spec);
        high.prepare (spec);
    }

    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        return l.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && l.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        update();
        juce::dsp::AudioBlock<float> block (buffer);
        juce::dsp::ProcessContextReplacing<float> context (block);
        low.process (context);
        mid.process (context);
        high.process (context);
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

private:
    using Band = juce::dsp::ProcessorDuplicator<juce::dsp::IIR::Filter<float>,
                                                juce::dsp::IIR::Coefficients<float>>;
    Band low, mid, high;
    double rate = 44100.0;

    float gain (const char* id) const
    {
        return juce::Decibels::decibelsToGain (params.getRawParameterValue (id)->load());
    }

    void update()
    {
        using C = juce::dsp::IIR::ArrayCoefficients<float>;
        *low.state = C::makeLowShelf (rate, 150.0f, 0.707f, gain ("low"));
        *mid.state = C::makePeakFilter (rate, 1000.0f, 0.8f, gain ("mid"));
        *high.state = C::makeHighShelf (rate, 6000.0f, 0.707f, gain ("high"));
    }
};

class MiniEQEditor : public juce::AudioProcessorEditor
{
public:
    explicit MiniEQEditor (MiniEQ& p) : AudioProcessorEditor (p)
    {
        const char* ids[] = { "low", "mid", "high" };
        const char* names[] = { "Graves", "Medios", "Agudos" };

        for (int i = 0; i < 3; ++i)
        {
            knobs[i].setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
            knobs[i].setTextBoxStyle (juce::Slider::TextBoxBelow, false, 80, 20);
            addAndMakeVisible (knobs[i]);
            labels[i].setText (names[i], juce::dontSendNotification);
            labels[i].setJustificationType (juce::Justification::centred);
            addAndMakeVisible (labels[i]);
            attachments[i] = std::make_unique<APVTS::SliderAttachment> (p.params, ids[i], knobs[i]);
        }
        setSize (360, 180);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff20242b));
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (10);
        const int width = area.getWidth() / 3;
        for (int i = 0; i < 3; ++i)
        {
            auto column = area.removeFromLeft (width);
            labels[i].setBounds (column.removeFromTop (25));
            knobs[i].setBounds (column);
        }
    }

private:
    juce::Slider knobs[3];
    juce::Label labels[3];
    std::unique_ptr<APVTS::SliderAttachment> attachments[3];
};

juce::AudioProcessorEditor* MiniEQ::createEditor() { return new MiniEQEditor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new MiniEQ(); }
