#pragma once  // Prevent repeated inclusion of this header.

#include "Detection.hpp"  // Detection values written into the report.

#include <filesystem>  // File paths for input and output files.
#include <string>      // Text processing for JSON values.
#include <vector>      // List of detections.

// Create a JSON report containing all final dent detections.
class ReportWriter {
public:
    // Save input-image information and detections to a JSON file.
    static void saveJson(
        const std::filesystem::path& outputPath,       // JSON destination.
        const std::filesystem::path& inputImage,       // Analyzed image path.
        const std::vector<Detection>& detections);     // Final detections.

private:
    // Escape special characters so a string is valid inside JSON.
    static std::string escapeJson(const std::string& value);

    // Return the current UTC time in ISO 8601 format.
    static std::string currentTimestampUtc();
};
