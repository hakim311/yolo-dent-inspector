#include "DamageAnalyzer.hpp"  // Estimate dent size and severity.
#include "ReportWriter.hpp"    // Save the JSON report.
#include "Visualizer.hpp"      // Draw boxes and labels.
#include "YoloDetector.hpp"    // Run YOLO ONNX inference.

#include <opencv2/highgui.hpp>   // Display the annotated image.
#include <opencv2/imgcodecs.hpp> // Read and write image files.

#include <cstdlib>     // EXIT_SUCCESS, EXIT_FAILURE, and std::exit.
#include <filesystem>  // Work with input/output paths.
#include <iostream>    // Console input and output.
#include <stdexcept>   // Command-line and runtime errors.
#include <string>      // Command-line text values.

namespace {
// Store all configurable command-line settings and their defaults.
struct Options {
    std::filesystem::path input{"images/sample_car_panel.png"};
    std::filesystem::path model{"models/dent_model.onnx"};
    std::filesystem::path classes{"config/classes.txt"};
    std::filesystem::path outputDirectory{"output"};
    float confidence{0.45F};              // Minimum accepted YOLO confidence.
    float nms{0.50F};                     // Overlap threshold for duplicate removal.
    int inputSize{640};                   // Square YOLO input dimension.
    double pixelsPerMillimeter{0.0};      // Optional camera calibration.
    bool noDisplay{false};                // Skip the OpenCV window when true.
};

// Print available command-line arguments and one example command.
void printHelp() {
    std::cout
        << "YOLO Dent Inspector - YOLO/ONNX dent detection\n\n"
        << "Usage:\n"
        << "  dent_inspector [options]\n\n"
        << "Options:\n"
        << "  --input PATH              Input image\n"
        << "  --model PATH              YOLO ONNX model\n"
        << "  --classes PATH            Single class name (dent)\n"
        << "  --output-dir PATH         Output folder\n"
        << "  --confidence VALUE        Confidence threshold (default: 0.45)\n"
        << "  --nms VALUE               NMS IoU threshold (default: 0.50)\n"
        << "  --input-size PIXELS       Square model input size (default: 640)\n"
        << "  --pixels-per-mm VALUE     Optional calibration factor\n"
        << "  --no-display              Save results without opening a window\n"
        << "  --help                    Show this help\n\n"
        << "Example:\n"
        << "  dent_inspector --input images/sample_car_panel.png "
           "--model models/dent_model.onnx --classes config/classes.txt "
           "--output-dir output --no-display\n";
}

// Return the value after an option and advance the argument index.
std::string requireValue(int& index, int argumentCount, char* arguments[]) {
    if (index + 1 >= argumentCount) {  // The option was the last argument.
        throw std::invalid_argument(
            std::string("Missing value after ") + arguments[index]);
    }
    return arguments[++index];  // Move to and return the option's value.
}

// Read command-line arguments, convert their types, and validate the settings.
Options parseArguments(int argumentCount, char* arguments[]) {
    Options options;  // Begin with the default values above.

    for (int index = 1; index < argumentCount; ++index) {
        const std::string argument = arguments[index];  // Current option name.

        if (argument == "--help" || argument == "-h") {
            printHelp();
            std::exit(EXIT_SUCCESS);  // Help is a successful early exit.
        }
        if (argument == "--input") {
            options.input = requireValue(index, argumentCount, arguments);
        } else if (argument == "--model") {
            options.model = requireValue(index, argumentCount, arguments);
        } else if (argument == "--classes") {
            options.classes = requireValue(index, argumentCount, arguments);
        } else if (argument == "--output-dir") {
            options.outputDirectory =
                requireValue(index, argumentCount, arguments);
        } else if (argument == "--confidence") {
            options.confidence =
                std::stof(requireValue(index, argumentCount, arguments));
        } else if (argument == "--nms") {
            options.nms =
                std::stof(requireValue(index, argumentCount, arguments));
        } else if (argument == "--input-size") {
            options.inputSize =
                std::stoi(requireValue(index, argumentCount, arguments));
        } else if (argument == "--pixels-per-mm") {
            options.pixelsPerMillimeter =
                std::stod(requireValue(index, argumentCount, arguments));
        } else if (argument == "--no-display") {
            options.noDisplay = true;  // This flag has no following value.
        } else {
            throw std::invalid_argument("Unknown argument: " + argument);
        }
    }

    // Reject invalid values before loading files or starting inference.
    if (options.confidence < 0.0F || options.confidence > 1.0F) {
        throw std::invalid_argument("--confidence must be between 0 and 1.");
    }
    if (options.nms < 0.0F || options.nms > 1.0F) {
        throw std::invalid_argument("--nms must be between 0 and 1.");
    }
    if (options.inputSize <= 0) {
        throw std::invalid_argument("--input-size must be greater than zero.");
    }
    if (options.pixelsPerMillimeter < 0.0) {
        throw std::invalid_argument("--pixels-per-mm cannot be negative.");
    }

    return options;  // Return the complete validated configuration.
}
} // namespace

// Run the complete application: load files, detect dents, analyze, save, and display.
int main(int argc, char* argv[]) {
    try {
        const Options options = parseArguments(argc, argv);  // Read user settings.

        if (!std::filesystem::exists(options.model)) {
            throw std::runtime_error(
                "YOLO model not found: " + options.model.string());
        }
        if (!std::filesystem::exists(options.classes)) {
            throw std::runtime_error(
                "Classes file not found: " + options.classes.string());
        }

        const cv::Mat image =
            cv::imread(options.input.string(), cv::IMREAD_COLOR);  // Load BGR image.
        if (image.empty()) {
            throw std::runtime_error(
                "Could not load input image: " + options.input.string());
        }

        YoloDetector detector(
            options.model.string(),
            options.classes.string(),
            {options.inputSize, options.inputSize},
            options.confidence,
            options.nms);  // Load the classes and ONNX network.

        std::vector<Detection> detections =
            detector.detect(image);  // Run letterbox, ONNX inference, parsing, and NMS.

        DamageAnalyzer::analyze(
            detections,
            options.pixelsPerMillimeter);  // Add diameter and severity values.

        const cv::Mat annotated =
            Visualizer::drawDetections(image, detections);  // Draw final results.

        std::filesystem::create_directories(
            options.outputDirectory);  // Create the output folder when missing.

        const std::string stem = options.input.stem().string();  // Input name only.
        const std::filesystem::path imageOutput =
            options.outputDirectory / (stem + "_annotated.jpg");
        const std::filesystem::path reportOutput =
            options.outputDirectory / (stem + "_report.json");

        if (!cv::imwrite(imageOutput.string(), annotated)) {
            throw std::runtime_error(
                "Could not save annotated image: " + imageOutput.string());
        }

        ReportWriter::saveJson(
            reportOutput,
            options.input,
            detections);  // Save machine-readable detection details.

        std::cout
            << "\nAnalysis complete\n"
            << "Detector: YOLO\n"
            << "Detected dents: " << detections.size() << "\n"
            << "Annotated image: " << imageOutput << "\n"
            << "JSON report: " << reportOutput << "\n";

        if (!options.noDisplay) {
            cv::imshow("YOLO Dent Inspector", annotated);  // Open result window.
            std::cout << "Press any key in the image window to close.\n";
            cv::waitKey(0);  // Wait until the user presses a key.
        }

        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n\n";  // Explain failure.
        printHelp();
        return EXIT_FAILURE;
    }
}
