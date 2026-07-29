#include "ReportWriter.hpp"  // ReportWriter declarations.

#include <chrono>     // Current system time.
#include <ctime>      // UTC time conversion.
#include <fstream>    // Write the JSON file.
#include <iomanip>    // Number and timestamp formatting.
#include <sstream>    // Build escaped strings and timestamps.
#include <stdexcept>  // Report file errors.

// Escape quotes, backslashes, control characters, and line breaks for JSON.
std::string ReportWriter::escapeJson(const std::string& value) {
    std::ostringstream output;  // Build the safe JSON string here.

    for (const unsigned char character : value) {  // Check every input character.
        switch (character) {
            case '"': output << "\\\""; break;  // Escape quotation marks.
            case '\\': output << "\\\\"; break; // Escape backslashes.
            case '\b': output << "\\b"; break;   // Escape backspace.
            case '\f': output << "\\f"; break;   // Escape form feed.
            case '\n': output << "\\n"; break;   // Escape newline.
            case '\r': output << "\\r"; break;   // Escape carriage return.
            case '\t': output << "\\t"; break;   // Escape tab.
            default:
                if (character < 0x20U) {  // JSON cannot contain raw control characters.
                    output << "\\u"
                           << std::hex << std::setw(4) << std::setfill('0')
                           << static_cast<int>(character)
                           << std::dec << std::setfill(' ');  // Write as a four-digit Unicode escape.
                } else {
                    output << static_cast<char>(character);  // Keep normal text unchanged.
                }
                break;
        }
    }

    return output.str();  // Return the escaped JSON-safe text.
}

// Return the current UTC date and time as YYYY-MM-DDTHH:MM:SSZ.
std::string ReportWriter::currentTimestampUtc() {
    const auto now = std::chrono::system_clock::now();  // Read current system time.
    const std::time_t currentTime =
        std::chrono::system_clock::to_time_t(now);      // Convert to time_t.
    std::tm utcTime{};                                  // Store broken-down UTC time.

#ifdef _WIN32
    gmtime_s(&utcTime, &currentTime);  // Thread-safe UTC conversion on Windows.
#else
    gmtime_r(&currentTime, &utcTime);  // Thread-safe UTC conversion on Linux/macOS.
#endif

    std::ostringstream output;
    output << std::put_time(&utcTime, "%Y-%m-%dT%H:%M:%SZ");  // ISO 8601 format.
    return output.str();
}

// Write all detections and measurements into one structured JSON report.
void ReportWriter::saveJson(
    const std::filesystem::path& outputPath,
    const std::filesystem::path& inputImage,
    const std::vector<Detection>& detections) {

    std::ofstream output(outputPath);  // Create or replace the report file.
    if (!output) {
        throw std::runtime_error(
            "Could not create JSON report: " + outputPath.string());
    }

    // Write report metadata and open the detections array.
    output << "{\n"
           << "  \"generated_at_utc\": \""
           << currentTimestampUtc() << "\",\n"
           << "  \"input_image\": \""
           << escapeJson(inputImage.string()) << "\",\n"
           << "  \"detector\": \"yolo\",\n"
           << "  \"dent_count\": " << detections.size() << ",\n"
           << "  \"detections\": [\n";

    for (std::size_t index = 0; index < detections.size(); ++index) {
        const Detection& detection = detections[index];  // Current dent to serialize.

        // Write identity, confidence, box coordinates, and pixel diameter.
        output << "    {\n"
               << "      \"id\": " << index + 1 << ",\n"
               << "      \"class_id\": " << detection.classId << ",\n"
               << "      \"class_name\": \""
               << escapeJson(detection.className) << "\",\n"
               << "      \"confidence\": "
               << std::fixed << std::setprecision(4)
               << detection.confidence << ",\n"
               << "      \"bounding_box\": {\n"
               << "        \"x\": " << detection.box.x << ",\n"
               << "        \"y\": " << detection.box.y << ",\n"
               << "        \"width\": " << detection.box.width << ",\n"
               << "        \"height\": " << detection.box.height << "\n"
               << "      },\n"
               << "      \"diameter_pixels\": "
               << std::setprecision(2) << detection.diameterPixels << ",\n";

        if (detection.diameterMillimeters >= 0.0) {
            output << "      \"diameter_mm\": "
                   << std::setprecision(2)
                   << detection.diameterMillimeters << ",\n";  // Calibrated value.
        } else {
            output << "      \"diameter_mm\": null,\n";  // No calibration supplied.
        }

        output << "      \"severity\": \""
               << escapeJson(detection.severity) << "\"\n"
               << "    }"
               << (index + 1 < detections.size() ? "," : "")
               << "\n";  // Add a comma except after the final detection.
    }

    output << "  ]\n}\n";  // Close the array and JSON object.
    if (!output) {
        throw std::runtime_error(
            "Failed while writing JSON report: " + outputPath.string());
    }
}
