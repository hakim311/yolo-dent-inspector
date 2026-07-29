#include "DamageAnalyzer.hpp"  // DamageAnalyzer declarations.

namespace {
// Default severity limits used when only pixel measurements are available.
constexpr double smallPixelsMaximum = 35.0;
constexpr double mediumPixelsMaximum = 75.0;

// Preferred severity limits when camera calibration provides millimeters.
constexpr double smallMillimetersMaximum = 20.0;
constexpr double mediumMillimetersMaximum = 50.0;
} // namespace

// Estimate dent diameter and severity for every YOLO detection.
void DamageAnalyzer::analyze(
    std::vector<Detection>& detections,
    double pixelsPerMillimeter) {

    for (Detection& detection : detections) {  // Update every detection in place.
        detection.diameterPixels =
            (static_cast<double>(detection.box.width) +
             static_cast<double>(detection.box.height)) /
            2.0;  // Approximate diameter as the average box width and height.

        detection.diameterMillimeters =
            pixelsPerMillimeter > 0.0
                ? detection.diameterPixels / pixelsPerMillimeter
                : -1.0;  // Convert to mm only when calibration is available.

        detection.severity = classifySeverity(
            detection.diameterPixels,
            detection.diameterMillimeters);  // Assign small, medium, or large.
    }
}

// Classify one dent using millimeters when available, otherwise pixels.
std::string DamageAnalyzer::classifySeverity(
    double diameterPixels,
    double diameterMillimeters) {

    if (diameterMillimeters >= 0.0) {  // Prefer real-world millimeter thresholds.
        if (diameterMillimeters <= smallMillimetersMaximum) {
            return "small";
        }
        if (diameterMillimeters <= mediumMillimetersMaximum) {
            return "medium";
        }
        return "large";
    }

    // Pixel thresholds are only approximate when no camera calibration exists.
    if (diameterPixels <= smallPixelsMaximum) {
        return "small";
    }
    if (diameterPixels <= mediumPixelsMaximum) {
        return "medium";
    }
    return "large";
}
