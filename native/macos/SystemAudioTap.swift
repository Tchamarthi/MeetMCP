// meetmcp-systemaudio: streams everything the Mac is playing as raw
// little-endian float32, 16 kHz, mono PCM on stdout.
//
// Uses a Core Audio process tap (macOS 14.2+) on all processes, attached to a
// private aggregate device. Unlike WASAPI loopback this captures every output
// device at once. The first run triggers the "System Audio Recording"
// permission prompt for the app that launched it (e.g. Terminal).
//
// Stop with SIGTERM/SIGINT or by closing stdout; the tap and aggregate device
// are always destroyed on exit.

import AVFoundation
import AudioToolbox
import CoreAudio
import Foundation

let targetRate = 16_000.0

func log(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

func fail(_ s: String, _ status: OSStatus = 0) -> Never {
    log("error: \(s)\(status != 0 ? " (OSStatus \(status))" : "")")
    exit(1)
}

func address(_ selector: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(mSelector: selector,
                               mScope: kAudioObjectPropertyScopeGlobal,
                               mElement: kAudioObjectPropertyElementMain)
}

func defaultOutputUID() -> String {
    var addr = address(kAudioHardwarePropertyDefaultSystemOutputDevice)
    var dev = AudioObjectID(kAudioObjectUnknown)
    var size = UInt32(MemoryLayout<AudioObjectID>.size)
    var st = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &dev)
    guard st == noErr else { fail("cannot read default output device", st) }

    var uidAddr = address(kAudioDevicePropertyDeviceUID)
    var uid: Unmanaged<CFString>?
    size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    st = AudioObjectGetPropertyData(dev, &uidAddr, 0, nil, &size, &uid)
    guard st == noErr, let u = uid else { fail("cannot read output device UID", st) }
    return u.takeRetainedValue() as String
}

final class Tap {
    var tapID = AudioObjectID(kAudioObjectUnknown)
    var aggID = AudioObjectID(kAudioObjectUnknown)
    var procID: AudioDeviceIOProcID?
    let queue = DispatchQueue(label: "meetmcp.tap.io", qos: .userInteractive)
    let writeQueue = DispatchQueue(label: "meetmcp.tap.write")
    var converter: AVAudioConverter!
    var callbacks = 0
    var written = 0
    var convErrors = 0
    var inFormat: AVAudioFormat!
    let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: targetRate,
                                  channels: 1, interleaved: false)!

    func start() {
        let desc = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
        desc.uuid = UUID()
        desc.name = "MeetMCP system audio"
        desc.isPrivate = true
        desc.muteBehavior = .unmuted

        var st = AudioHardwareCreateProcessTap(desc, &tapID)
        guard st == noErr else { fail("AudioHardwareCreateProcessTap failed", st) }

        var fmtAddr = address(kAudioTapPropertyFormat)
        var asbd = AudioStreamBasicDescription()
        var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        st = AudioObjectGetPropertyData(tapID, &fmtAddr, 0, nil, &size, &asbd)
        guard st == noErr else { fail("cannot read tap format", st) }
        guard let f = AVAudioFormat(streamDescription: &asbd) else { fail("unsupported tap format") }
        inFormat = f
        guard let conv = AVAudioConverter(from: inFormat, to: outFormat) else { fail("cannot create converter") }
        conv.downmix = true
        converter = conv

        let outputUID = defaultOutputUID()
        let aggDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey: "MeetMCP-Tap",
            kAudioAggregateDeviceUIDKey: "meetmcp.tap." + UUID().uuidString,
            kAudioAggregateDeviceMainSubDeviceKey: outputUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceSubDeviceListKey: [[kAudioSubDeviceUIDKey: outputUID]],
            kAudioAggregateDeviceTapListKey: [[
                kAudioSubTapDriftCompensationKey: true,
                kAudioSubTapUIDKey: desc.uuid.uuidString,
            ]],
        ]
        st = AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &aggID)
        guard st == noErr else { fail("AudioHardwareCreateAggregateDevice failed", st) }

        st = AudioDeviceCreateIOProcIDWithBlock(&procID, aggID, queue) { [weak self] _, inInput, _, _, _ in
            self?.handle(inInput)
        }
        guard st == noErr else { fail("AudioDeviceCreateIOProcIDWithBlock failed", st) }
        st = AudioDeviceStart(aggID, procID)
        guard st == noErr else { fail("AudioDeviceStart failed", st) }
        log("READY rate=\(Int(inFormat.sampleRate)) channels=\(inFormat.channelCount) -> 16000 mono")
    }

    func handle(_ input: UnsafePointer<AudioBufferList>) {
        callbacks += 1
        guard let inBuf = AVAudioPCMBuffer(pcmFormat: inFormat, bufferListNoCopy: input, deallocator: nil),
              inBuf.frameLength > 0 else { return }
        let cap = AVAudioFrameCount(Double(inBuf.frameLength) * targetRate / inFormat.sampleRate) + 64
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: cap) else { return }
        var consumed = false
        var err: NSError?
        converter.convert(to: outBuf, error: &err) { _, status in
            if consumed { status.pointee = .noDataNow; return nil }
            consumed = true
            status.pointee = .haveData
            return inBuf
        }
        if err != nil || outBuf.frameLength == 0 { convErrors += 1; return }
        written += Int(outBuf.frameLength)
        let n = Int(outBuf.frameLength)
        let data = Data(bytes: outBuf.floatChannelData![0], count: n * MemoryLayout<Float>.size)
        writeQueue.async {
            let ok = data.withUnsafeBytes { raw -> Bool in
                fwrite(raw.baseAddress, 1, raw.count, stdout) == raw.count
            }
            fflush(stdout)
            if !ok { self.stop(); exit(0) }  // reader went away
        }
    }

    func stop() {
        if CommandLine.arguments.contains("--debug") {
            log("callbacks=\(callbacks) frames=\(written) (\(String(format: "%.1f", Double(written) / targetRate)) s) convErrors=\(convErrors)")
            if callbacks == 0 {
                log("note: no audio was captured. The tap only delivers audio while something is playing; "
                    + "if audio was playing, check System Settings > Privacy & Security > Screen & System Audio Recording.")
            }
        }
        if aggID != kAudioObjectUnknown {
            AudioDeviceStop(aggID, procID)
            if let p = procID { AudioDeviceDestroyIOProcID(aggID, p) }
            AudioHardwareDestroyAggregateDevice(aggID)
            aggID = AudioObjectID(kAudioObjectUnknown)
        }
        if tapID != kAudioObjectUnknown {
            AudioHardwareDestroyProcessTap(tapID)
            tapID = AudioObjectID(kAudioObjectUnknown)
        }
    }
}

if CommandLine.arguments.contains("--check") {
    log("ok")
    exit(0)
}

signal(SIGPIPE, SIG_IGN)
let tap = Tap()
var sources: [DispatchSourceSignal] = []
for sig in [SIGTERM, SIGINT, SIGHUP] {
    signal(sig, SIG_IGN)
    let s = DispatchSource.makeSignalSource(signal: sig, queue: .main)
    s.setEventHandler { tap.stop(); exit(0) }
    s.resume()
    sources.append(s)
}
tap.start()
dispatchMain()
