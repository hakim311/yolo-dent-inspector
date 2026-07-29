#pragma once  // Prevent repeated inclusion of this header.

#include "Detection.hpp"  // Detection objects that will be analyzed.
#include <string>          // std::string return type for severity.
#include <vector>          // std::vector list of detections.

// Estimate each dent's diameter and classify its severity.
class DamageAnalyzer {
public:
    // Fill diameter and severity fields for every detection.
    static void analyze(
        std::vector<Detection>& detections,       // Detections to update.
        double pixelsPerMillimeter = 0.0);        // Optional camera calibration.

    // Convert a measured diameter into small, medium, or large.
    static std::string classifySeverity(
        double diameterPixels,                    // Diameter measured in pixels.
        double diameterMillimeters = -1.0);       // Diameter in mm when available.
};
