#pragma once  // Prevent this header from being included more than once.

#include <opencv2/core.hpp>  // Provides cv::Rect for bounding boxes.

#include <string>  // Provides std::string for the class name and severity.

// Store all information about one dent predicted by YOLO.
struct Detection {
    int classId{-1};                  // Numeric model class, for example 0.
    std::string className{"dent"};   // Readable class name from classes.txt.
    float confidence{0.0F};           // Model confidence between 0 and 1.
    cv::Rect box{};                   // Bounding box in the original image.

    // DamageAnalyzer fills these fields after YOLO inference.
    double diameterPixels{0.0};       // Estimated dent diameter in pixels.
    double diameterMillimeters{-1.0}; // Diameter in mm, or -1 without calibration.
    std::string severity{"unknown"}; // Final size category: small, medium, or large.
};
