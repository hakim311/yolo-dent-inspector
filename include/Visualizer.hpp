#pragma once  // Prevent repeated inclusion of this header.

#include "Detection.hpp"   // Bounding boxes and detection information.
#include <opencv2/core.hpp> // cv::Mat image type.
#include <vector>           // List of detections.

// Draw bounding boxes, labels, and a dent-count summary on an image.
class Visualizer {
public:
    // Return a copy of the image with all detections drawn on it.
    static cv::Mat drawDetections(
        const cv::Mat& image,                         // Original image.
        const std::vector<Detection>& detections);   // Dents to visualize.
};
