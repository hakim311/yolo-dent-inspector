#include "Visualizer.hpp"  // Visualizer declarations.

#include <opencv2/imgproc.hpp>  // Rectangle and text drawing functions.

#include <algorithm>  // std::min, std::max, and std::clamp.
#include <iomanip>    // Confidence percentage formatting.
#include <sstream>    // Build text labels.
#include <string>     // Summary text.

// Draw every detection and a total-count summary on a copy of the input image.
cv::Mat Visualizer::drawDetections(
    const cv::Mat& image,
    const std::vector<Detection>& detections) {

    cv::Mat result = image.clone();  // Keep the original image unchanged.

    for (std::size_t index = 0; index < detections.size(); ++index) {
        const Detection& detection = detections[index];  // Current dent.

        cv::rectangle(
            result,
            detection.box,
            cv::Scalar(0, 0, 255),
            2);  // Draw a red two-pixel bounding box.

        std::ostringstream label;  // Build text such as "#1 dent 92% small".
        label << "#" << index + 1 << " "
              << detection.className << " "
              << std::fixed << std::setprecision(0)
              << detection.confidence * 100.0F << "% "
              << detection.severity;

        int baseline = 0;  // OpenCV writes the text baseline here.
        const cv::Size textSize = cv::getTextSize(
            label.str(),
            cv::FONT_HERSHEY_SIMPLEX,
            0.52,
            1,
            &baseline);  // Measure label size before placing it.

        const int maxTextX =
            std::max(0, result.cols - textSize.width - 8);  // Furthest safe X.
        const int textX =
            std::clamp(detection.box.x, 0, maxTextX);       // Keep label in image.

        const int preferredTextY =
            std::max(textSize.height + 8, detection.box.y); // Prefer box top.
        const int textY =
            std::min(preferredTextY, result.rows - 1);      // Keep text below bottom.
        const int backgroundTop =
            std::max(0, textY - textSize.height - 7);       // Label background top.
        const int backgroundHeight =
            std::min(textSize.height + 9,
                     result.rows - backgroundTop);          // Safe background height.

        if (backgroundHeight > 0) {  // Draw only when a valid area remains.
            cv::rectangle(
                result,
                {textX,
                 backgroundTop,
                 std::min(textSize.width + 8, result.cols - textX),
                 backgroundHeight},
                cv::Scalar(0, 0, 255),
                cv::FILLED);  // Draw a filled red label background.

            cv::putText(
                result,
                label.str(),
                {textX + 4, std::max(textSize.height, textY - 3)},
                cv::FONT_HERSHEY_SIMPLEX,
                0.52,
                cv::Scalar(255, 255, 255),
                1,
                cv::LINE_AA);  // Draw readable white anti-aliased text.
        }
    }

    const std::string summary =
        "Detected dents: " + std::to_string(detections.size());  // Total count.

    int baseline = 0;
    const cv::Size summarySize = cv::getTextSize(
        summary,
        cv::FONT_HERSHEY_SIMPLEX,
        0.65,
        2,
        &baseline);  // Measure summary before drawing its background.

    const int summaryWidth =
        std::min(summarySize.width + 16, std::max(0, result.cols - 10));
    const int summaryHeight =
        std::min(summarySize.height + 16, std::max(0, result.rows - 10));

    if (summaryWidth > 0 && summaryHeight > 0) {
        cv::rectangle(
            result,
            {10, 10, summaryWidth, summaryHeight},
            cv::Scalar(30, 30, 30),
            cv::FILLED);  // Draw dark summary background in the top-left corner.

        cv::putText(
            result,
            summary,
            {18, std::min(result.rows - 1, 10 + summarySize.height + 3)},
            cv::FONT_HERSHEY_SIMPLEX,
            0.65,
            cv::Scalar(255, 255, 255),
            2,
            cv::LINE_AA);  // Draw the total dent count in white.
    }

    return result;  // Return the annotated copy.
}
