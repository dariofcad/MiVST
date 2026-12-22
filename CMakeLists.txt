cmake_minimum_required(VERSION 3.22)
set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "")
set(CMAKE_OSX_DEPLOYMENT_TARGET 11.0 CACHE STRING "")
project(MiniEQ VERSION 0.1.2)

include(FetchContent)
FetchContent_Declare(JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG 9.0.7
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(JUCE)

juce_add_plugin(MiniEQ
    PRODUCT_NAME "MiniEQ"
    COMPANY_NAME "dariofcad"
    PLUGIN_MANUFACTURER_CODE Dfca
    PLUGIN_CODE Meq1
    FORMATS VST3 AU
    AU_MAIN_TYPE kAudioUnitType_Effect
    VST3_CATEGORIES Fx EQ)

target_sources(MiniEQ PRIVATE Source/Plugin.cpp)
target_compile_features(MiniEQ PRIVATE cxx_std_20)
target_compile_definitions(MiniEQ PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(MiniEQ
    PRIVATE juce::juce_audio_utils juce::juce_dsp
    PUBLIC juce::juce_recommended_config_flags)

juce_add_plugin(AnalogDelay
    PRODUCT_NAME "AnalogDelay"
    COMPANY_NAME "dariofcad"
    PLUGIN_MANUFACTURER_CODE Dfca
    PLUGIN_CODE Adly
    FORMATS VST3 AU
    AU_MAIN_TYPE kAudioUnitType_Effect
    VST3_CATEGORIES Fx Delay)

target_sources(AnalogDelay PRIVATE Source/AnalogDelay.cpp)
target_compile_features(AnalogDelay PRIVATE cxx_std_20)
target_compile_definitions(AnalogDelay PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(AnalogDelay
    PRIVATE juce::juce_audio_utils juce::juce_dsp
    PUBLIC juce::juce_recommended_config_flags)

# macOS requiere firma adhoc completa (no linker-signed) para que Logic acepte los AU
if (APPLE)
    foreach (target MiniEQ AnalogDelay)
        foreach (format AU VST3)
            if (format STREQUAL "AU")
                set (ext "component")
            else()
                set (ext "vst3")
            endif()
            set (bundle "${CMAKE_BINARY_DIR}/${target}_artefacts/$<CONFIG>/${format}/${target}.${ext}")
            add_custom_command (TARGET ${target}_${format} POST_BUILD
                COMMAND xattr -cr "${bundle}"
                COMMAND codesign --force --sign - "${bundle}"
                VERBATIM)
        endforeach()
    endforeach()
endif()
