#include "YoloDetector.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

// Load the class name and the trained ONNX model.
YoloDetector::YoloDetector(
    const std::string& modelPath,
    const std::string& classesPath,
    cv::Size inputSize,
    float confidenceThreshold,
    float nmsThreshold)
    : classNames_(loadClassNames(classesPath)),
      inputSize_(inputSize),
      confidenceThreshold_(confidenceThreshold),
      nmsThreshold_(nmsThreshold) {

    if (classNames_.size() != 1) {
        throw std::runtime_error(
            "This simple version expects exactly one class: dent.");
    }

    network_ = cv::dnn::readNetFromONNX(modelPath);

    if (network_.empty()) {
        throw std::runtime_error("Could not load ONNX model: " + modelPath);
    }

    // Run the model through OpenCV on the CPU.
    network_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    network_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}


// Read the single class name from classes.txt.
std::vector<std::string> YoloDetector::loadClassNames(
    const std::string& path) {

    std::ifstream file(path);

    if (!file) {
        throw std::runtime_error("Could not open classes file: " + path);
    }

    std::vector<std::string> names;
    std::string line;

    while (std::getline(file, line)) {
        // Remove the extra Windows line-ending character.
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        if (!line.empty()) {
            names.push_back(line);
        }
    }

    return names;
}


// Resize the image without stretching and add gray padding.
cv::Mat YoloDetector::letterbox(
    const cv::Mat& image,
    LetterboxInfo& info) const {

    if (image.empty()) {
        throw std::invalid_argument("Input image is empty.");
    }

    const float scaleX =
        static_cast<float>(inputSize_.width) / image.cols;

    const float scaleY =
        static_cast<float>(inputSize_.height) / image.rows;

    // The smaller scale keeps the complete image visible.
    info.scale = std::min(scaleX, scaleY);

    const int newWidth =
        static_cast<int>(std::round(image.cols * info.scale));

    const int newHeight =
        static_cast<int>(std::round(image.rows * info.scale));

    info.padX = (inputSize_.width - newWidth) / 2;
    info.padY = (inputSize_.height - newHeight) / 2;

    cv::Mat resized;
    cv::resize(image, resized, {newWidth, newHeight});

    cv::Mat padded;
    cv::copyMakeBorder(
        resized,
        padded,
        info.padY,
        inputSize_.height - newHeight - info.padY,
        info.padX,
        inputSize_.width - newWidth - info.padX,
        cv::BORDER_CONSTANT,
        cv::Scalar(114, 114, 114));

    return padded;
}


// Convert a YOLO box back to coordinates in the original image.
cv::Rect YoloDetector::mapBoxToOriginal(
    float centerX,
    float centerY,
    float width,
    float height,
    const cv::Size& originalSize,
    const LetterboxInfo& info) const {

    const float left =
        (centerX - width / 2.0F - info.padX) / info.scale;

    const float top =
        (centerY - height / 2.0F - info.padY) / info.scale;

    const float right =
        (centerX + width / 2.0F - info.padX) / info.scale;

    const float bottom =
        (centerY + height / 2.0F - info.padY) / info.scale;

    const int x1 = std::clamp(
        static_cast<int>(std::round(left)),
        0,
        originalSize.width - 1);

    const int y1 = std::clamp(
        static_cast<int>(std::round(top)),
        0,
        originalSize.height - 1);

    const int x2 = std::clamp(
        static_cast<int>(std::round(right)),
        0,
        originalSize.width - 1);

    const int y2 = std::clamp(
        static_cast<int>(std::round(bottom)),
        0,
        originalSize.height - 1);

    return {x1, y1, std::max(0, x2 - x1), std::max(0, y2 - y1)};
}


// Prepare one image, run YOLO, and return the detections.
std::vector<Detection> YoloDetector::detect(const cv::Mat& image) {
    LetterboxInfo info;
    const cv::Mat prepared = letterbox(image, info);

    cv::Mat blob;

    cv::dnn::blobFromImage(
        prepared,
        blob,
        1.0 / 255.0, // Change pixels from 0-255 to 0-1.
        inputSize_,
        cv::Scalar(),
        true,        // Change OpenCV BGR into YOLO RGB.
        false,
        CV_32F);

    network_.setInput(blob);

    std::vector<cv::Mat> outputs;
    network_.forward(outputs, network_.getUnconnectedOutLayersNames());

    if (outputs.empty()) {
        throw std::runtime_error("YOLO returned no output.");
    }

    return parseOutput(outputs.front(), image.size(), info);
}


// Read this project's YOLO11 output, filter boxes, and apply NMS.
std::vector<Detection> YoloDetector::parseOutput(
    const cv::Mat& rawOutput,
    const cv::Size& originalSize,
    const LetterboxInfo& info) const {

    if (rawOutput.empty() ||
        rawOutput.type() != CV_32F ||
        rawOutput.dims != 3 ||
        rawOutput.size[0] != 1) {

        throw std::runtime_error(
            "Expected YOLO11 output shaped [1, 5, predictions].");
    }

    if (!rawOutput.isContinuous()) {
        throw std::runtime_error("YOLO output tensor is not continuous.");
    }

    // Remove the batch dimension: [1, 5, 8400] becomes [5, 8400].
    cv::Mat attributes = rawOutput.reshape(1, rawOutput.size[1]);

    if (attributes.rows != 5) {
        throw std::runtime_error(
            "This simple version expects one class and five attributes.");
    }

    // Make every row one possible detection: [8400, 5].
    cv::Mat predictions;
    cv::transpose(attributes, predictions);

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;

    for (int i = 0; i < predictions.rows; ++i) {
        const float* row = predictions.ptr<float>(i);
        const float confidence = row[4];

        if (confidence < confidenceThreshold_) {
            continue;
        }

        const cv::Rect box = mapBoxToOriginal(
            row[0], // Center X.
            row[1], // Center Y.
            row[2], // Width.
            row[3], // Height.
            originalSize,
            info);

        if (box.area() > 0) {
            boxes.push_back(box);
            scores.push_back(confidence);
        }
    }

    // Remove overlapping boxes that describe the same dent.
    std::vector<int> keptIndices;

    cv::dnn::NMSBoxes(
        boxes,
        scores,
        confidenceThreshold_,
        nmsThreshold_,
        keptIndices);

    std::vector<Detection> detections;

    for (const int index : keptIndices) {
        Detection detection;
        detection.classId = 0;
        detection.className = classNames_[0];
        detection.confidence = scores[index];
        detection.box = boxes[index];

        detections.push_back(detection);
    }

    // Number detections from top to bottom, then left to right.
    std::sort(
        detections.begin(),
        detections.end(),
        [](const Detection& first, const Detection& second) {
            if (first.box.y != second.box.y) {
                return first.box.y < second.box.y;
            }

            return first.box.x < second.box.x;
        });

    return detections;
}