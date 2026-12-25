/*
 * ClearMic Virtual Microphone — CoreAudio HAL AudioServerPlugIn
 *
 * MIT License
 *
 * Exposes a clean, 48 kHz stereo Float32 virtual loopback microphone named
 * "ClearMic". ClearMic.app writes cleaned audio to the output stream and
 * Discord / Zoom / FaceTime read that audio from the input stream.
 *
 * DeviceCanBeDefaultDevice is 1 for Input and 0 for Output (and 0 for System
 * Output) so installing ClearMic never hijacks the user's speakers or music.
 */

#include <CoreAudio/AudioServerPlugIn.h>
#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Constants & Object IDs
 * ------------------------------------------------------------------------- */

#define kClearMic_PlugInObjectID   kAudioObjectPlugInObject
#define kClearMic_DeviceObjectID   2U
#define kClearMic_InputStreamID    3U
#define kClearMic_OutputStreamID   4U

#define kClearMic_SampleRate       48000.0
#define kClearMic_Channels         2U
#define kClearMic_BytesPerFrame    (kClearMic_Channels * (UInt32)sizeof(Float32))

#define kClearMic_RingFrames       65536U /* power of two, ~1.36 s at 48 kHz */
#define kClearMic_RingMask         (kClearMic_RingFrames - 1U)
#define kClearMic_ZeroTSPeriod     16384U
#define kClearMic_MinBufferFrames  16U
#define kClearMic_MaxBufferFrames  4096U

#define kClearMic_StaleSeconds     0.25

static const AudioStreamBasicDescription kClearMic_StreamFormat = {
    .mSampleRate       = kClearMic_SampleRate,
    .mFormatID         = kAudioFormatLinearPCM,
    .mFormatFlags      = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
    .mBytesPerPacket   = kClearMic_BytesPerFrame,
    .mFramesPerPacket  = 1U,
    .mBytesPerFrame    = kClearMic_BytesPerFrame,
    .mChannelsPerFrame = kClearMic_Channels,
    .mBitsPerChannel   = 32U,
    .mReserved         = 0U
};

static inline CFStringRef ClearMic_DeviceName(void)   { return CFSTR("ClearMic"); }
static inline CFStringRef ClearMic_Manufacturer(void) { return CFSTR("ClearMic"); }
static inline CFStringRef ClearMic_DeviceUID(void)    { return CFSTR("com.clearmic.virtualmic.48k"); }
static inline CFStringRef ClearMic_ModelUID(void)     { return CFSTR("com.clearmic.virtualmic.model"); }
static inline CFStringRef ClearMic_InStreamName(void) { return CFSTR("ClearMic Input"); }
static inline CFStringRef ClearMic_OutStreamName(void){ return CFSTR("ClearMic Output"); }

/* -------------------------------------------------------------------------
 * Driver State
 * ------------------------------------------------------------------------- */

static pthread_mutex_t gStateMutex = PTHREAD_MUTEX_INITIALIZER;
static AudioServerPlugInHostRef gHost = NULL;
static _Atomic uint32_t gRefCount = 0;
static _Atomic uint32_t gIOClientCount = 0;
static _Atomic uint64_t gAnchorHostTime = 0;
static _Atomic uint32_t gBufferFrameSize = 256U;
static Float64 gHostTicksPerFrame = 1.0;

/* Lock-free sample-time ring buffer (written by WriteMix, read by ReadInput). */
static float gRingBuffer[kClearMic_RingFrames * kClearMic_Channels];
static _Atomic uint64_t gLastWriteEndSample = 0;
static _Atomic uint64_t gLastWriteHostTime = 0;
static _Atomic uint32_t gHasEverWritten = 0;

/* -------------------------------------------------------------------------
 * Helpers
 * ------------------------------------------------------------------------- */

static bool ClearMic_FormatMatches(const AudioStreamBasicDescription *fmt) {
    if (fmt == NULL) return false;
    return fabs(fmt->mSampleRate - kClearMic_SampleRate) < 1.0
        && fmt->mFormatID == kAudioFormatLinearPCM
        && fmt->mChannelsPerFrame == kClearMic_Channels
        && fmt->mBitsPerChannel == 32U
        && (fmt->mFormatFlags & kAudioFormatFlagIsFloat) != 0U;
}

static OSStatus ClearMic_CopyCFString(CFStringRef src, UInt32 inDataSize, UInt32 *outDataSize, void *outData) {
    if (inDataSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
    CFRetain(src);
    *((CFStringRef *)outData) = src;
    *outDataSize = (UInt32)sizeof(CFStringRef);
    return 0;
}

static OSStatus ClearMic_CopyUInt32(UInt32 value, UInt32 inDataSize, UInt32 *outDataSize, void *outData) {
    if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
    *((UInt32 *)outData) = value;
    *outDataSize = (UInt32)sizeof(UInt32);
    return 0;
}

static OSStatus ClearMic_CopyFloat64(Float64 value, UInt32 inDataSize, UInt32 *outDataSize, void *outData) {
    if (inDataSize < sizeof(Float64)) return kAudioHardwareBadPropertySizeError;
    *((Float64 *)outData) = value;
    *outDataSize = (UInt32)sizeof(Float64);
    return 0;
}

/* -------------------------------------------------------------------------
 * IUnknown
 * ------------------------------------------------------------------------- */

static HRESULT ClearMic_QueryInterface(void *inDriver, REFIID inUUID, LPVOID *outInterface) {
    if (outInterface == NULL) return E_POINTER;
    *outInterface = NULL;

    CFUUIDRef requested = CFUUIDCreateFromUUIDBytes(NULL, inUUID);
    if (requested == NULL) return E_NOINTERFACE;

    bool match = CFEqual(requested, IUnknownUUID)
              || CFEqual(requested, kAudioServerPlugInDriverInterfaceUUID);
    CFRelease(requested);

    if (match) {
        atomic_fetch_add_explicit(&gRefCount, 1U, memory_order_relaxed);
        *outInterface = inDriver;
        return S_OK;
    }

    return E_NOINTERFACE;
}

static ULONG ClearMic_AddRef(void *inDriver) {
    (void)inDriver;
    return atomic_fetch_add_explicit(&gRefCount, 1U, memory_order_relaxed) + 1U;
}

static ULONG ClearMic_Release(void *inDriver) {
    (void)inDriver;
    uint32_t prev = atomic_load_explicit(&gRefCount, memory_order_relaxed);
    while (prev > 0U) {
        if (atomic_compare_exchange_weak_explicit(
                &gRefCount, &prev, prev - 1U, memory_order_acq_rel, memory_order_relaxed)) {
            return prev - 1U;
        }
    }
    return 0U;
}

/* -------------------------------------------------------------------------
 * Lifecycle
 * ------------------------------------------------------------------------- */

static OSStatus ClearMic_Initialize(AudioServerPlugInDriverRef inDriver, AudioServerPlugInHostRef inHost) {
    (void)inDriver;
    pthread_mutex_lock(&gStateMutex);
    gHost = inHost;

    struct mach_timebase_info tb;
    mach_timebase_info(&tb);
    Float64 hostFreq = ((Float64)tb.denom / (Float64)tb.numer) * 1000000000.0;
    gHostTicksPerFrame = hostFreq / kClearMic_SampleRate;

    memset(gRingBuffer, 0, sizeof(gRingBuffer));
    atomic_store_explicit(&gHasEverWritten, 0U, memory_order_release);
    atomic_store_explicit(&gLastWriteEndSample, 0ULL, memory_order_release);
    atomic_store_explicit(&gLastWriteHostTime, 0ULL, memory_order_release);
    atomic_store_explicit(&gIOClientCount, 0U, memory_order_release);
    atomic_store_explicit(&gAnchorHostTime, mach_absolute_time(), memory_order_release);
    pthread_mutex_unlock(&gStateMutex);
    return 0;
}

static OSStatus ClearMic_CreateDevice(
    AudioServerPlugInDriverRef inDriver,
    CFDictionaryRef inDescription,
    const AudioServerPlugInClientInfo *inClientInfo,
    AudioObjectID *outDeviceObjectID
) {
    (void)inDriver; (void)inDescription; (void)inClientInfo; (void)outDeviceObjectID;
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus ClearMic_DestroyDevice(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID) {
    (void)inDriver; (void)inDeviceObjectID;
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus ClearMic_AddDeviceClient(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inDeviceObjectID,
    const AudioServerPlugInClientInfo *inClientInfo
) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientInfo;
    return 0;
}

static OSStatus ClearMic_RemoveDeviceClient(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inDeviceObjectID,
    const AudioServerPlugInClientInfo *inClientInfo
) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientInfo;
    return 0;
}

static OSStatus ClearMic_PerformDeviceConfigurationChange(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inDeviceObjectID,
    UInt64 inChangeAction,
    void *inChangeInfo
) {
    (void)inDriver; (void)inDeviceObjectID; (void)inChangeAction; (void)inChangeInfo;
    return 0;
}

static OSStatus ClearMic_AbortDeviceConfigurationChange(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inDeviceObjectID,
    UInt64 inChangeAction,
    void *inChangeInfo
) {
    (void)inDriver; (void)inDeviceObjectID; (void)inChangeAction; (void)inChangeInfo;
    return 0;
}

/* -------------------------------------------------------------------------
 * Property Dispatch: PlugIn
 * ------------------------------------------------------------------------- */

static Boolean ClearMic_PlugInHasProperty(const AudioObjectPropertyAddress *addr) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyManufacturer:
        case kAudioObjectPropertyOwnedObjects:
        case kAudioPlugInPropertyDeviceList:
        case kAudioPlugInPropertyTranslateUIDToDevice:
        case kAudioPlugInPropertyResourceBundle:
            return true;
        default:
            return false;
    }
}

static OSStatus ClearMic_PlugInGetPropertyDataSize(const AudioObjectPropertyAddress *addr, UInt32 *outSize) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
            *outSize = (UInt32)sizeof(AudioClassID);
            return 0;
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyOwnedObjects:
        case kAudioPlugInPropertyDeviceList:
        case kAudioPlugInPropertyTranslateUIDToDevice:
            *outSize = (UInt32)sizeof(AudioObjectID);
            return 0;
        case kAudioObjectPropertyManufacturer:
        case kAudioPlugInPropertyResourceBundle:
            *outSize = (UInt32)sizeof(CFStringRef);
            return 0;
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus ClearMic_PlugInGetPropertyData(
    const AudioObjectPropertyAddress *addr,
    UInt32 inQualifierSize,
    const void *inQualifierData,
    UInt32 inDataSize,
    UInt32 *outDataSize,
    void *outData
) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
            return ClearMic_CopyUInt32(kAudioObjectClassID, inDataSize, outDataSize, outData);
        case kAudioObjectPropertyClass:
            return ClearMic_CopyUInt32(kAudioPlugInClassID, inDataSize, outDataSize, outData);
        case kAudioObjectPropertyOwner:
            return ClearMic_CopyUInt32(kAudioObjectUnknown, inDataSize, outDataSize, outData);
        case kAudioObjectPropertyManufacturer:
            return ClearMic_CopyCFString(ClearMic_Manufacturer(), inDataSize, outDataSize, outData);
        case kAudioObjectPropertyOwnedObjects:
        case kAudioPlugInPropertyDeviceList:
            return ClearMic_CopyUInt32(kClearMic_DeviceObjectID, inDataSize, outDataSize, outData);
        case kAudioPlugInPropertyTranslateUIDToDevice: {
            if (inQualifierSize < sizeof(CFStringRef) || inQualifierData == NULL) {
                return kAudioHardwareBadPropertySizeError;
            }
            CFStringRef uid = *((const CFStringRef *)inQualifierData);
            AudioObjectID devID = kAudioObjectUnknown;
            if (uid != NULL && CFEqual(uid, ClearMic_DeviceUID())) {
                devID = kClearMic_DeviceObjectID;
            }
            return ClearMic_CopyUInt32(devID, inDataSize, outDataSize, outData);
        }
        case kAudioPlugInPropertyResourceBundle:
            return ClearMic_CopyCFString(CFSTR(""), inDataSize, outDataSize, outData);
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

/* -------------------------------------------------------------------------
 * Property Dispatch: Device
 * ------------------------------------------------------------------------- */

static Boolean ClearMic_DeviceHasProperty(const AudioObjectPropertyAddress *addr) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyName:
        case kAudioObjectPropertyManufacturer:
        case kAudioObjectPropertyOwnedObjects:
        case kAudioDevicePropertyDeviceUID:
        case kAudioDevicePropertyModelUID:
        case kAudioDevicePropertyTransportType:
        case kAudioDevicePropertyRelatedDevices:
        case kAudioDevicePropertyClockDomain:
        case kAudioDevicePropertyDeviceIsAlive:
        case kAudioDevicePropertyDeviceIsRunning:
        case kAudioDevicePropertyDeviceIsRunningSomewhere:
        case kAudioDevicePropertyDeviceCanBeDefaultDevice:
        case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
        case kAudioDevicePropertyLatency:
        case kAudioDevicePropertyStreams:
        case kAudioObjectPropertyControlList:
        case kAudioDevicePropertySafetyOffset:
        case kAudioDevicePropertyNominalSampleRate:
        case kAudioDevicePropertyAvailableNominalSampleRates:
        case kAudioDevicePropertyIsHidden:
        case kAudioDevicePropertyPreferredChannelsForStereo:
        case kAudioDevicePropertyPreferredChannelLayout:
        case kAudioDevicePropertyZeroTimeStampPeriod:
        case kAudioDevicePropertyClockAlgorithm:
        case kAudioDevicePropertyClockIsStable:
        case kAudioDevicePropertyStreamConfiguration:
        case kAudioDevicePropertyBufferFrameSize:
        case kAudioDevicePropertyBufferFrameSizeRange:
            return true;
        default:
            return false;
    }
}

static OSStatus ClearMic_DeviceIsPropertySettable(const AudioObjectPropertyAddress *addr, Boolean *outIsSettable) {
    switch (addr->mSelector) {
        case kAudioDevicePropertyNominalSampleRate:
        case kAudioDevicePropertyBufferFrameSize:
            *outIsSettable = true;
            return 0;
        default:
            if (ClearMic_DeviceHasProperty(addr)) {
                *outIsSettable = false;
                return 0;
            }
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus ClearMic_DeviceGetPropertyDataSize(const AudioObjectPropertyAddress *addr, UInt32 *outSize) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
            *outSize = (UInt32)sizeof(AudioClassID);
            return 0;
        case kAudioObjectPropertyOwner:
        case kAudioDevicePropertyRelatedDevices:
            *outSize = (UInt32)sizeof(AudioObjectID);
            return 0;
        case kAudioObjectPropertyName:
        case kAudioObjectPropertyManufacturer:
        case kAudioDevicePropertyDeviceUID:
        case kAudioDevicePropertyModelUID:
            *outSize = (UInt32)sizeof(CFStringRef);
            return 0;
        case kAudioObjectPropertyOwnedObjects:
        case kAudioDevicePropertyStreams:
            if (addr->mScope == kAudioObjectPropertyScopeInput || addr->mScope == kAudioObjectPropertyScopeOutput) {
                *outSize = (UInt32)sizeof(AudioObjectID);
            } else {
                *outSize = 2U * (UInt32)sizeof(AudioObjectID);
            }
            return 0;
        case kAudioObjectPropertyControlList:
            *outSize = 0U;
            return 0;
        case kAudioDevicePropertyTransportType:
        case kAudioDevicePropertyClockDomain:
        case kAudioDevicePropertyDeviceIsAlive:
        case kAudioDevicePropertyDeviceIsRunning:
        case kAudioDevicePropertyDeviceIsRunningSomewhere:
        case kAudioDevicePropertyDeviceCanBeDefaultDevice:
        case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
        case kAudioDevicePropertyLatency:
        case kAudioDevicePropertySafetyOffset:
        case kAudioDevicePropertyIsHidden:
        case kAudioDevicePropertyZeroTimeStampPeriod:
        case kAudioDevicePropertyClockAlgorithm:
        case kAudioDevicePropertyClockIsStable:
        case kAudioDevicePropertyBufferFrameSize:
            *outSize = (UInt32)sizeof(UInt32);
            return 0;
        case kAudioDevicePropertyNominalSampleRate:
            *outSize = (UInt32)sizeof(Float64);
            return 0;
        case kAudioDevicePropertyAvailableNominalSampleRates:
        case kAudioDevicePropertyBufferFrameSizeRange:
            *outSize = (UInt32)sizeof(AudioValueRange);
            return 0;
        case kAudioDevicePropertyPreferredChannelsForStereo:
            *outSize = 2U * (UInt32)sizeof(UInt32);
            return 0;
        case kAudioDevicePropertyPreferredChannelLayout:
            *outSize = (UInt32)sizeof(AudioChannelLayout);
            return 0;
        case kAudioDevicePropertyStreamConfiguration:
            if (addr->mScope == kAudioObjectPropertyScopeInput || addr->mScope == kAudioObjectPropertyScopeOutput) {
                *outSize = (UInt32)sizeof(AudioBufferList);
            } else {
                *outSize = (UInt32)sizeof(UInt32);
            }
            return 0;
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus ClearMic_DeviceGetPropertyData(
    const AudioObjectPropertyAddress *addr,
    UInt32 inDataSize,
    UInt32 *outDataSize,
    void *outData
) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
            return ClearMic_CopyUInt32(kAudioObjectClassID, inDataSize, outDataSize, outData);
        case kAudioObjectPropertyClass:
            return ClearMic_CopyUInt32(kAudioDeviceClassID, inDataSize, outDataSize, outData);
        case kAudioObjectPropertyOwner:
            return ClearMic_CopyUInt32(kClearMic_PlugInObjectID, inDataSize, outDataSize, outData);
        case kAudioObjectPropertyName:
            return ClearMic_CopyCFString(ClearMic_DeviceName(), inDataSize, outDataSize, outData);
        case kAudioObjectPropertyManufacturer:
            return ClearMic_CopyCFString(ClearMic_Manufacturer(), inDataSize, outDataSize, outData);
        case kAudioDevicePropertyDeviceUID:
            return ClearMic_CopyCFString(ClearMic_DeviceUID(), inDataSize, outDataSize, outData);
        case kAudioDevicePropertyModelUID:
            return ClearMic_CopyCFString(ClearMic_ModelUID(), inDataSize, outDataSize, outData);
        case kAudioDevicePropertyTransportType:
            return ClearMic_CopyUInt32(kAudioDeviceTransportTypeVirtual, inDataSize, outDataSize, outData);
        case kAudioDevicePropertyRelatedDevices:
            return ClearMic_CopyUInt32(kClearMic_DeviceObjectID, inDataSize, outDataSize, outData);
        case kAudioDevicePropertyClockDomain:
        case kAudioDevicePropertyLatency:
        case kAudioDevicePropertySafetyOffset:
        case kAudioDevicePropertyIsHidden:
            return ClearMic_CopyUInt32(0U, inDataSize, outDataSize, outData);
        case kAudioDevicePropertyDeviceIsAlive:
        case kAudioDevicePropertyClockIsStable:
            return ClearMic_CopyUInt32(1U, inDataSize, outDataSize, outData);
        case kAudioDevicePropertyDeviceIsRunning:
        case kAudioDevicePropertyDeviceIsRunningSomewhere:
            return ClearMic_CopyUInt32(
                atomic_load_explicit(&gIOClientCount, memory_order_acquire) > 0U ? 1U : 0U,
                inDataSize, outDataSize, outData
            );
        case kAudioDevicePropertyDeviceCanBeDefaultDevice: {
            /* Input only — never allow macOS to auto-pick ClearMic as system speakers. */
            UInt32 canDefault = (addr->mScope == kAudioObjectPropertyScopeInput) ? 1U : 0U;
            return ClearMic_CopyUInt32(canDefault, inDataSize, outDataSize, outData);
        }
        case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
            return ClearMic_CopyUInt32(0U, inDataSize, outDataSize, outData);
        case kAudioObjectPropertyOwnedObjects:
        case kAudioDevicePropertyStreams: {
            AudioObjectID *ids = (AudioObjectID *)outData;
            if (addr->mScope == kAudioObjectPropertyScopeInput) {
                return ClearMic_CopyUInt32(kClearMic_InputStreamID, inDataSize, outDataSize, outData);
            } else if (addr->mScope == kAudioObjectPropertyScopeOutput) {
                return ClearMic_CopyUInt32(kClearMic_OutputStreamID, inDataSize, outDataSize, outData);
            } else {
                if (inDataSize < 2U * sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
                ids[0] = kClearMic_InputStreamID;
                ids[1] = kClearMic_OutputStreamID;
                *outDataSize = 2U * (UInt32)sizeof(AudioObjectID);
                return 0;
            }
        }
        case kAudioObjectPropertyControlList:
            *outDataSize = 0U;
            return 0;
        case kAudioDevicePropertyNominalSampleRate:
            return ClearMic_CopyFloat64(kClearMic_SampleRate, inDataSize, outDataSize, outData);
        case kAudioDevicePropertyAvailableNominalSampleRates: {
            if (inDataSize < sizeof(AudioValueRange)) return kAudioHardwareBadPropertySizeError;
            AudioValueRange *range = (AudioValueRange *)outData;
            range->mMinimum = kClearMic_SampleRate;
            range->mMaximum = kClearMic_SampleRate;
            *outDataSize = (UInt32)sizeof(AudioValueRange);
            return 0;
        }
        case kAudioDevicePropertyPreferredChannelsForStereo: {
            if (inDataSize < 2U * sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            UInt32 *ch = (UInt32 *)outData;
            ch[0] = 1U;
            ch[1] = 2U;
            *outDataSize = 2U * (UInt32)sizeof(UInt32);
            return 0;
        }
        case kAudioDevicePropertyPreferredChannelLayout: {
            if (inDataSize < sizeof(AudioChannelLayout)) return kAudioHardwareBadPropertySizeError;
            AudioChannelLayout *layout = (AudioChannelLayout *)outData;
            memset(layout, 0, sizeof(AudioChannelLayout));
            layout->mChannelLayoutTag = kAudioChannelLayoutTag_Stereo;
            *outDataSize = (UInt32)sizeof(AudioChannelLayout);
            return 0;
        }
        case kAudioDevicePropertyZeroTimeStampPeriod:
            return ClearMic_CopyUInt32(kClearMic_ZeroTSPeriod, inDataSize, outDataSize, outData);
        case kAudioDevicePropertyClockAlgorithm:
            return ClearMic_CopyUInt32(kAudioDeviceClockAlgorithmSimpleIIR, inDataSize, outDataSize, outData);
        case kAudioDevicePropertyStreamConfiguration: {
            if (addr->mScope == kAudioObjectPropertyScopeInput || addr->mScope == kAudioObjectPropertyScopeOutput) {
                if (inDataSize < sizeof(AudioBufferList)) return kAudioHardwareBadPropertySizeError;
                AudioBufferList *abl = (AudioBufferList *)outData;
                UInt32 frames = atomic_load_explicit(&gBufferFrameSize, memory_order_relaxed);
                abl->mNumberBuffers = 1U;
                abl->mBuffers[0].mNumberChannels = kClearMic_Channels;
                abl->mBuffers[0].mDataByteSize = frames * kClearMic_BytesPerFrame;
                abl->mBuffers[0].mData = NULL;
                *outDataSize = (UInt32)sizeof(AudioBufferList);
                return 0;
            }
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            ((AudioBufferList *)outData)->mNumberBuffers = 0U;
            *outDataSize = (UInt32)sizeof(UInt32);
            return 0;
        }
        case kAudioDevicePropertyBufferFrameSize:
            return ClearMic_CopyUInt32(
                atomic_load_explicit(&gBufferFrameSize, memory_order_relaxed),
                inDataSize, outDataSize, outData
            );
        case kAudioDevicePropertyBufferFrameSizeRange: {
            if (inDataSize < sizeof(AudioValueRange)) return kAudioHardwareBadPropertySizeError;
            AudioValueRange *range = (AudioValueRange *)outData;
            range->mMinimum = (Float64)kClearMic_MinBufferFrames;
            range->mMaximum = (Float64)kClearMic_MaxBufferFrames;
            *outDataSize = (UInt32)sizeof(AudioValueRange);
            return 0;
        }
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus ClearMic_DeviceSetPropertyData(
    const AudioObjectPropertyAddress *addr,
    UInt32 inDataSize,
    const void *inData
) {
    switch (addr->mSelector) {
        case kAudioDevicePropertyNominalSampleRate: {
            if (inDataSize < sizeof(Float64) || inData == NULL) return kAudioHardwareBadPropertySizeError;
            Float64 rate = *((const Float64 *)inData);
            if (fabs(rate - kClearMic_SampleRate) >= 1.0) return kAudioDeviceUnsupportedFormatError;
            return 0;
        }
        case kAudioDevicePropertyBufferFrameSize: {
            if (inDataSize < sizeof(UInt32) || inData == NULL) return kAudioHardwareBadPropertySizeError;
            UInt32 frames = *((const UInt32 *)inData);
            if (frames < kClearMic_MinBufferFrames) frames = kClearMic_MinBufferFrames;
            if (frames > kClearMic_MaxBufferFrames) frames = kClearMic_MaxBufferFrames;
            atomic_store_explicit(&gBufferFrameSize, frames, memory_order_release);
            return 0;
        }
        default:
            return kAudioHardwareUnsupportedOperationError;
    }
}

/* -------------------------------------------------------------------------
 * Property Dispatch: Streams (Input = 3, Output = 4)
 * ------------------------------------------------------------------------- */

static Boolean ClearMic_StreamHasProperty(const AudioObjectPropertyAddress *addr) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyName:
        case kAudioStreamPropertyIsActive:
        case kAudioStreamPropertyDirection:
        case kAudioStreamPropertyTerminalType:
        case kAudioStreamPropertyStartingChannel:
        case kAudioStreamPropertyLatency:
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat:
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats:
            return true;
        default:
            return false;
    }
}

static OSStatus ClearMic_StreamIsPropertySettable(const AudioObjectPropertyAddress *addr, Boolean *outIsSettable) {
    switch (addr->mSelector) {
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat:
            *outIsSettable = true;
            return 0;
        default:
            if (ClearMic_StreamHasProperty(addr)) {
                *outIsSettable = false;
                return 0;
            }
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus ClearMic_StreamGetPropertyDataSize(const AudioObjectPropertyAddress *addr, UInt32 *outSize) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
            *outSize = (UInt32)sizeof(AudioClassID);
            return 0;
        case kAudioObjectPropertyOwner:
            *outSize = (UInt32)sizeof(AudioObjectID);
            return 0;
        case kAudioObjectPropertyName:
            *outSize = (UInt32)sizeof(CFStringRef);
            return 0;
        case kAudioStreamPropertyIsActive:
        case kAudioStreamPropertyDirection:
        case kAudioStreamPropertyTerminalType:
        case kAudioStreamPropertyStartingChannel:
        case kAudioStreamPropertyLatency:
            *outSize = (UInt32)sizeof(UInt32);
            return 0;
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat:
            *outSize = (UInt32)sizeof(AudioStreamBasicDescription);
            return 0;
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats:
            *outSize = (UInt32)sizeof(AudioStreamRangedDescription);
            return 0;
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus ClearMic_StreamGetPropertyData(
    AudioObjectID objectID,
    const AudioObjectPropertyAddress *addr,
    UInt32 inDataSize,
    UInt32 *outDataSize,
    void *outData
) {
    bool isInput = (objectID == kClearMic_InputStreamID);
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
            return ClearMic_CopyUInt32(kAudioObjectClassID, inDataSize, outDataSize, outData);
        case kAudioObjectPropertyClass:
            return ClearMic_CopyUInt32(kAudioStreamClassID, inDataSize, outDataSize, outData);
        case kAudioObjectPropertyOwner:
            return ClearMic_CopyUInt32(kClearMic_DeviceObjectID, inDataSize, outDataSize, outData);
        case kAudioObjectPropertyName:
            return ClearMic_CopyCFString(
                isInput ? ClearMic_InStreamName() : ClearMic_OutStreamName(),
                inDataSize, outDataSize, outData
            );
        case kAudioStreamPropertyIsActive:
        case kAudioStreamPropertyStartingChannel:
            return ClearMic_CopyUInt32(1U, inDataSize, outDataSize, outData);
        case kAudioStreamPropertyDirection:
            /* CoreAudio convention: 1 = input, 0 = output. */
            return ClearMic_CopyUInt32(isInput ? 1U : 0U, inDataSize, outDataSize, outData);
        case kAudioStreamPropertyTerminalType:
            return ClearMic_CopyUInt32(
                isInput ? kAudioStreamTerminalTypeMicrophone : kAudioStreamTerminalTypeSpeaker,
                inDataSize, outDataSize, outData
            );
        case kAudioStreamPropertyLatency:
            return ClearMic_CopyUInt32(0U, inDataSize, outDataSize, outData);
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat: {
            if (inDataSize < sizeof(AudioStreamBasicDescription)) return kAudioHardwareBadPropertySizeError;
            *((AudioStreamBasicDescription *)outData) = kClearMic_StreamFormat;
            *outDataSize = (UInt32)sizeof(AudioStreamBasicDescription);
            return 0;
        }
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats: {
            if (inDataSize < sizeof(AudioStreamRangedDescription)) return kAudioHardwareBadPropertySizeError;
            AudioStreamRangedDescription *ranged = (AudioStreamRangedDescription *)outData;
            ranged->mFormat = kClearMic_StreamFormat;
            ranged->mSampleRateRange.mMinimum = kClearMic_SampleRate;
            ranged->mSampleRateRange.mMaximum = kClearMic_SampleRate;
            *outDataSize = (UInt32)sizeof(AudioStreamRangedDescription);
            return 0;
        }
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus ClearMic_StreamSetPropertyData(
    const AudioObjectPropertyAddress *addr,
    UInt32 inDataSize,
    const void *inData
) {
    switch (addr->mSelector) {
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat: {
            if (inDataSize < sizeof(AudioStreamBasicDescription) || inData == NULL) {
                return kAudioHardwareBadPropertySizeError;
            }
            if (!ClearMic_FormatMatches((const AudioStreamBasicDescription *)inData)) {
                return kAudioDeviceUnsupportedFormatError;
            }
            return 0;
        }
        default:
            return kAudioHardwareUnsupportedOperationError;
    }
}

/* -------------------------------------------------------------------------
 * Generic Property Entrypoints
 * ------------------------------------------------------------------------- */

static Boolean ClearMic_HasProperty(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inObjectID,
    pid_t inClientProcessID,
    const AudioObjectPropertyAddress *inAddress
) {
    (void)inDriver; (void)inClientProcessID;
    if (inAddress == NULL) return false;
    switch (inObjectID) {
        case kClearMic_PlugInObjectID:
            return ClearMic_PlugInHasProperty(inAddress);
        case kClearMic_DeviceObjectID:
            return ClearMic_DeviceHasProperty(inAddress);
        case kClearMic_InputStreamID:
        case kClearMic_OutputStreamID:
            return ClearMic_StreamHasProperty(inAddress);
        default:
            return false;
    }
}

static OSStatus ClearMic_IsPropertySettable(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inObjectID,
    pid_t inClientProcessID,
    const AudioObjectPropertyAddress *inAddress,
    Boolean *outIsSettable
) {
    (void)inDriver; (void)inClientProcessID;
    if (inAddress == NULL || outIsSettable == NULL) return kAudioHardwareIllegalOperationError;
    switch (inObjectID) {
        case kClearMic_PlugInObjectID:
            if (ClearMic_PlugInHasProperty(inAddress)) {
                *outIsSettable = false;
                return 0;
            }
            return kAudioHardwareUnknownPropertyError;
        case kClearMic_DeviceObjectID:
            return ClearMic_DeviceIsPropertySettable(inAddress, outIsSettable);
        case kClearMic_InputStreamID:
        case kClearMic_OutputStreamID:
            return ClearMic_StreamIsPropertySettable(inAddress, outIsSettable);
        default:
            return kAudioHardwareBadObjectError;
    }
}

static OSStatus ClearMic_GetPropertyDataSize(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inObjectID,
    pid_t inClientProcessID,
    const AudioObjectPropertyAddress *inAddress,
    UInt32 inQualifierDataSize,
    const void *inQualifierData,
    UInt32 *outDataSize
) {
    (void)inDriver; (void)inClientProcessID; (void)inQualifierDataSize; (void)inQualifierData;
    if (inAddress == NULL || outDataSize == NULL) return kAudioHardwareIllegalOperationError;
    switch (inObjectID) {
        case kClearMic_PlugInObjectID:
            return ClearMic_PlugInGetPropertyDataSize(inAddress, outDataSize);
        case kClearMic_DeviceObjectID:
            return ClearMic_DeviceGetPropertyDataSize(inAddress, outDataSize);
        case kClearMic_InputStreamID:
        case kClearMic_OutputStreamID:
            return ClearMic_StreamGetPropertyDataSize(inAddress, outDataSize);
        default:
            return kAudioHardwareBadObjectError;
    }
}

static OSStatus ClearMic_GetPropertyData(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inObjectID,
    pid_t inClientProcessID,
    const AudioObjectPropertyAddress *inAddress,
    UInt32 inQualifierDataSize,
    const void *inQualifierData,
    UInt32 inDataSize,
    UInt32 *outDataSize,
    void *outData
) {
    (void)inDriver; (void)inClientProcessID;
    if (inAddress == NULL || outDataSize == NULL || outData == NULL) {
        return kAudioHardwareIllegalOperationError;
    }
    switch (inObjectID) {
        case kClearMic_PlugInObjectID:
            return ClearMic_PlugInGetPropertyData(
                inAddress, inQualifierDataSize, inQualifierData, inDataSize, outDataSize, outData
            );
        case kClearMic_DeviceObjectID:
            return ClearMic_DeviceGetPropertyData(inAddress, inDataSize, outDataSize, outData);
        case kClearMic_InputStreamID:
        case kClearMic_OutputStreamID:
            return ClearMic_StreamGetPropertyData(inObjectID, inAddress, inDataSize, outDataSize, outData);
        default:
            return kAudioHardwareBadObjectError;
    }
}

static OSStatus ClearMic_SetPropertyData(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inObjectID,
    pid_t inClientProcessID,
    const AudioObjectPropertyAddress *inAddress,
    UInt32 inQualifierDataSize,
    const void *inQualifierData,
    UInt32 inDataSize,
    const void *inData
) {
    (void)inDriver; (void)inClientProcessID; (void)inQualifierDataSize; (void)inQualifierData;
    if (inAddress == NULL) return kAudioHardwareIllegalOperationError;
    switch (inObjectID) {
        case kClearMic_PlugInObjectID:
            return kAudioHardwareUnsupportedOperationError;
        case kClearMic_DeviceObjectID:
            return ClearMic_DeviceSetPropertyData(inAddress, inDataSize, inData);
        case kClearMic_InputStreamID:
        case kClearMic_OutputStreamID:
            return ClearMic_StreamSetPropertyData(inAddress, inDataSize, inData);
        default:
            return kAudioHardwareBadObjectError;
    }
}

/* -------------------------------------------------------------------------
 * Real-Time IO Operations
 * ------------------------------------------------------------------------- */

static OSStatus ClearMic_StartIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID) {
    (void)inDriver; (void)inClientID;
    if (inDeviceObjectID != kClearMic_DeviceObjectID) return kAudioHardwareBadObjectError;

    pthread_mutex_lock(&gStateMutex);
    uint32_t count = atomic_load_explicit(&gIOClientCount, memory_order_relaxed);
    if (count == 0U) {
        memset(gRingBuffer, 0, sizeof(gRingBuffer));
        atomic_store_explicit(&gHasEverWritten, 0U, memory_order_release);
        atomic_store_explicit(&gLastWriteEndSample, 0ULL, memory_order_release);
        atomic_store_explicit(&gLastWriteHostTime, 0ULL, memory_order_release);
        atomic_store_explicit(&gAnchorHostTime, mach_absolute_time(), memory_order_release);
    }
    atomic_store_explicit(&gIOClientCount, count + 1U, memory_order_release);
    pthread_mutex_unlock(&gStateMutex);
    return 0;
}

static OSStatus ClearMic_StopIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID) {
    (void)inDriver; (void)inClientID;
    if (inDeviceObjectID != kClearMic_DeviceObjectID) return kAudioHardwareBadObjectError;

    pthread_mutex_lock(&gStateMutex);
    uint32_t count = atomic_load_explicit(&gIOClientCount, memory_order_relaxed);
    if (count > 0U) {
        count -= 1U;
        atomic_store_explicit(&gIOClientCount, count, memory_order_release);
        if (count == 0U) {
            atomic_store_explicit(&gHasEverWritten, 0U, memory_order_release);
        }
    }
    pthread_mutex_unlock(&gStateMutex);
    return 0;
}

static OSStatus ClearMic_GetZeroTimeStamp(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inDeviceObjectID,
    UInt32 inClientID,
    Float64 *outSampleTime,
    UInt64 *outHostTime,
    UInt64 *outSeed
) {
    (void)inDriver; (void)inClientID;
    if (inDeviceObjectID != kClearMic_DeviceObjectID) return kAudioHardwareBadObjectError;
    if (outSampleTime == NULL || outHostTime == NULL || outSeed == NULL) {
        return kAudioHardwareIllegalOperationError;
    }

    uint64_t anchor = atomic_load_explicit(&gAnchorHostTime, memory_order_acquire);
    uint64_t now = mach_absolute_time();
    Float64 ticksPerCycle = gHostTicksPerFrame * (Float64)kClearMic_ZeroTSPeriod;
    uint64_t cycleCount = 0ULL;
    if (now > anchor && ticksPerCycle > 0.0) {
        cycleCount = (uint64_t)((Float64)(now - anchor) / ticksPerCycle);
    }

    *outSampleTime = (Float64)(cycleCount * (uint64_t)kClearMic_ZeroTSPeriod);
    *outHostTime = anchor + (uint64_t)((Float64)cycleCount * ticksPerCycle);
    *outSeed = 1ULL;
    return 0;
}

static OSStatus ClearMic_WillDoIOOperation(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inDeviceObjectID,
    UInt32 inClientID,
    UInt32 inOperationID,
    Boolean *outWillDo,
    Boolean *outWillDoInPlace
) {
    (void)inDriver; (void)inClientID;
    if (inDeviceObjectID != kClearMic_DeviceObjectID) return kAudioHardwareBadObjectError;
    if (outWillDo == NULL || outWillDoInPlace == NULL) return kAudioHardwareIllegalOperationError;

    switch (inOperationID) {
        case kAudioServerPlugInIOOperationWriteMix:
        case kAudioServerPlugInIOOperationReadInput:
            *outWillDo = true;
            *outWillDoInPlace = true;
            return 0;
        default:
            *outWillDo = false;
            *outWillDoInPlace = true;
            return 0;
    }
}

static OSStatus ClearMic_BeginIOOperation(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inDeviceObjectID,
    UInt32 inClientID,
    UInt32 inOperationID,
    UInt32 inIOBufferFrameSize,
    const AudioServerPlugInIOCycleInfo *inIOCycleInfo
) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientID;
    (void)inOperationID; (void)inIOBufferFrameSize; (void)inIOCycleInfo;
    return 0;
}

static OSStatus ClearMic_DoIOOperation(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inDeviceObjectID,
    AudioObjectID inStreamObjectID,
    UInt32 inClientID,
    UInt32 inOperationID,
    UInt32 inIOBufferFrameSize,
    const AudioServerPlugInIOCycleInfo *inIOCycleInfo,
    void *ioMainBuffer,
    void *ioSecondaryBuffer
) {
    (void)inDriver; (void)inStreamObjectID; (void)inClientID; (void)ioSecondaryBuffer;
    if (inDeviceObjectID != kClearMic_DeviceObjectID) return kAudioHardwareBadObjectError;
    if (ioMainBuffer == NULL || inIOCycleInfo == NULL) return 0;

    float *buf = (float *)ioMainBuffer;
    uint32_t frames = inIOBufferFrameSize;

    if (inOperationID == kAudioServerPlugInIOOperationWriteMix) {
        if (inIOCycleInfo->mOutputTime.mSampleTime < 0.0) return 0;
        uint64_t writeStart = (uint64_t)llround(inIOCycleInfo->mOutputTime.mSampleTime);
        uint32_t toWrite = (frames <= kClearMic_RingFrames) ? frames : kClearMic_RingFrames;
        uint32_t offset = frames - toWrite;

        for (uint32_t i = 0U; i < toWrite; ++i) {
            uint64_t slot = (writeStart + offset + i) & kClearMic_RingMask;
            uint64_t dst = slot * kClearMic_Channels;
            uint64_t src = (uint64_t)(offset + i) * kClearMic_Channels;
            gRingBuffer[dst]      = buf[src];
            gRingBuffer[dst + 1U] = buf[src + 1U];
        }

        atomic_store_explicit(&gLastWriteHostTime, mach_absolute_time(), memory_order_relaxed);
        atomic_store_explicit(&gLastWriteEndSample, writeStart + frames, memory_order_release);
        atomic_store_explicit(&gHasEverWritten, 1U, memory_order_release);
        return 0;
    }

    if (inOperationID == kAudioServerPlugInIOOperationReadInput) {
        uint32_t hasWritten = atomic_load_explicit(&gHasEverWritten, memory_order_acquire);
        if (hasWritten == 0U || inIOCycleInfo->mInputTime.mSampleTime < 0.0) {
            memset(buf, 0, (size_t)frames * kClearMic_Channels * sizeof(float));
            return 0;
        }

        uint64_t lastWriteEnd = atomic_load_explicit(&gLastWriteEndSample, memory_order_acquire);
        uint64_t lastWriteHost = atomic_load_explicit(&gLastWriteHostTime, memory_order_relaxed);
        uint64_t now = mach_absolute_time();
        uint64_t staleTicks = (uint64_t)(gHostTicksPerFrame * kClearMic_SampleRate * kClearMic_StaleSeconds);

        if (now < lastWriteHost || (now - lastWriteHost) > staleTicks) {
            memset(buf, 0, (size_t)frames * kClearMic_Channels * sizeof(float));
            return 0;
        }

        uint64_t readStart = (uint64_t)llround(inIOCycleInfo->mInputTime.mSampleTime);
        uint64_t validStart = (lastWriteEnd > kClearMic_RingFrames) ? (lastWriteEnd - kClearMic_RingFrames) : 0ULL;

        for (uint32_t i = 0U; i < frames; ++i) {
            uint64_t sampleIdx = readStart + i;
            uint64_t dst = (uint64_t)i * kClearMic_Channels;
            if (sampleIdx >= validStart && sampleIdx < lastWriteEnd) {
                uint64_t slot = sampleIdx & kClearMic_RingMask;
                uint64_t src = slot * kClearMic_Channels;
                buf[dst]      = gRingBuffer[src];
                buf[dst + 1U] = gRingBuffer[src + 1U];
            } else {
                buf[dst]      = 0.0f;
                buf[dst + 1U] = 0.0f;
            }
        }
        return 0;
    }

    return 0;
}

static OSStatus ClearMic_EndIOOperation(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inDeviceObjectID,
    UInt32 inClientID,
    UInt32 inOperationID,
    UInt32 inIOBufferFrameSize,
    const AudioServerPlugInIOCycleInfo *inIOCycleInfo
) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientID;
    (void)inOperationID; (void)inIOBufferFrameSize; (void)inIOCycleInfo;
    return 0;
}

/* -------------------------------------------------------------------------
 * COM Interface Table & Factory Export
 * ------------------------------------------------------------------------- */

static AudioServerPlugInDriverInterface gClearMicInterface = {
    ._reserved                        = NULL,
    .QueryInterface                   = ClearMic_QueryInterface,
    .AddRef                           = ClearMic_AddRef,
    .Release                          = ClearMic_Release,
    .Initialize                       = ClearMic_Initialize,
    .CreateDevice                     = ClearMic_CreateDevice,
    .DestroyDevice                    = ClearMic_DestroyDevice,
    .AddDeviceClient                  = ClearMic_AddDeviceClient,
    .RemoveDeviceClient               = ClearMic_RemoveDeviceClient,
    .PerformDeviceConfigurationChange = ClearMic_PerformDeviceConfigurationChange,
    .AbortDeviceConfigurationChange   = ClearMic_AbortDeviceConfigurationChange,
    .HasProperty                      = ClearMic_HasProperty,
    .IsPropertySettable               = ClearMic_IsPropertySettable,
    .GetPropertyDataSize              = ClearMic_GetPropertyDataSize,
    .GetPropertyData                  = ClearMic_GetPropertyData,
    .SetPropertyData                  = ClearMic_SetPropertyData,
    .StartIO                          = ClearMic_StartIO,
    .StopIO                           = ClearMic_StopIO,
    .GetZeroTimeStamp                 = ClearMic_GetZeroTimeStamp,
    .WillDoIOOperation                = ClearMic_WillDoIOOperation,
    .BeginIOOperation                 = ClearMic_BeginIOOperation,
    .DoIOOperation                    = ClearMic_DoIOOperation,
    .EndIOOperation                   = ClearMic_EndIOOperation
};

static AudioServerPlugInDriverInterface *gClearMicInterfacePtr = &gClearMicInterface;

__attribute__((visibility("default")))
void *ClearMic_Create(CFAllocatorRef inAllocator, CFUUIDRef inRequestedTypeUUID) {
    (void)inAllocator;
    if (inRequestedTypeUUID == NULL) return NULL;
    if (!CFEqual(inRequestedTypeUUID, kAudioServerPlugInTypeUUID)) return NULL;
    atomic_fetch_add_explicit(&gRefCount, 1U, memory_order_relaxed);
    return &gClearMicInterfacePtr;
}
