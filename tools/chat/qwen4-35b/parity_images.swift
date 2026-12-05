// The images parity_macos.py sends: PNGs with known text (or a known colour), drawn with CoreGraphics.
//   swift tools/chat/qwen4-35b/parity_images.swift OUTDIR
// one.png 512x256 "LR-4521"; two_a.png "ALPHA 17", two_b.png "BRAVO 42" (512x256); small.png 64x64 solid red;
// large.png 2560x1440 "ZEBRA 9031". Black text on white, a system font. The same inputs every run.
import AppKit
import Foundation

func png(_ path: String, _ w: Int, _ h: Int, text: String?, fill: NSColor = .white) {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h, bitsPerSample: 8,
                               samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                               bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    fill.setFill()
    NSRect(x: 0, y: 0, width: w, height: h).fill()
    if let text = text {
        let size = CGFloat(h) * 0.3
        let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.boldSystemFont(ofSize: size),
                                                    .foregroundColor: NSColor.black]
        let s = NSAttributedString(string: text, attributes: attrs)
        let b = s.size()
        s.draw(at: NSPoint(x: (CGFloat(w) - b.width) / 2, y: (CGFloat(h) - b.height) / 2))
    }
    NSGraphicsContext.restoreGraphicsState()
    try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: path))
}

let out = CommandLine.arguments[1]
try! FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
png("\(out)/one.png", 512, 256, text: "LR-4521")
png("\(out)/two_a.png", 512, 256, text: "ALPHA 17")
png("\(out)/two_b.png", 512, 256, text: "BRAVO 42")
png("\(out)/small.png", 64, 64, text: nil, fill: NSColor(srgbRed: 1, green: 0, blue: 0, alpha: 1))
png("\(out)/large.png", 2560, 1440, text: "ZEBRA 9031")
print("parity_images: wrote 5 PNGs to \(out)")
