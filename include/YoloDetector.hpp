#pragma once  // Prevent this header from being included more than once.

#include "Detection.hpp"  // Final Detection structure returned by the detector.

#include <opencv2/core.hpp>  // cv::Mat, cv::Size, and cv::Rect.
#include <opencv2/dnn.hpp>   // OpenCV neural-network support.

#include <string>  // File paths and class names.
#include <vector>  // Lists of classes and detections.

// Load a YOLO ONNX model and use it to detect dents in OpenCV images.
class YoloDetector {
public:
    // Prepare the detector by loading class names, model settings, and the ONNX network.
    YoloDetector(
        const std::string& modelPath,          // Path to the trained ONNX model.
        const std::string& classesPath,        // Path to classes.txt.
        cv::Size inputSize = {640, 640},       // Image size expected by YOLO.
        float confidenceThreshold = 0.45F,     // Minimum accepted confidence.
        float nmsThreshold = 0.50F);           // Overlap threshold for NMS.

    // Run the complete YOLO pipeline and return final dent detections.
    std::vector<Detection> detect(const cv::Mat& image);

private:
    // Remember how letterbox() resized and padded the image.
    struct LetterboxInfo {
        float scale{1.0F};  // Resize factor applied to the original image.
        int padX{0};        // Padding added on the left side.
        int padY{0};        // Padding added on the top side.
    };

    // Resize an image without stretching and pad it to the model input size.
    cv::Mat letterbox(
        const cv::Mat& image,  // Original input image.
        LetterboxInfo& info    // Receives the calculated scale and padding.
    ) const;

    // Convert the raw network tensor into filtered Detection objects.
    std::vector<Detection> parseOutput(
        const cv::Mat& rawOutput,            // Raw YOLO output tensor.
        const cv::Size& originalSize,        // Size before letterboxing.
        const LetterboxInfo& info            // Scale and padding used earlier.
    ) const;

    // Read non-empty class names from classes.txt.
    static std::vector<std::string> loadClassNames(
        const std::string& path);            // Path to the class-name file.

    // Undo letterbox scaling/padding and return a box in original-image coordinates.
    cv::Rect mapBoxToOriginal(
        float centerX,                       // Box center X in model coordinates.
        float centerY,                       // Box center Y in model coordinates.
        float width,                         // Box width in model coordinates.
        float height,                        // Box height in model coordinates.
        const cv::Size& originalSize,        // Original image dimensions.
        const LetterboxInfo& info            // Scale and padding to undo.
    ) const;

    cv::dnn::Net network_;                   // Loaded ONNX neural network.
    std::vector<std::string> classNames_;    // Class ID to readable-name mapping.
    cv::Size inputSize_;                     // Model input size, normally 640x640.
    float confidenceThreshold_;              // Reject predictions below this value.
    float nmsThreshold_;                     // Remove highly overlapping boxes.
};
