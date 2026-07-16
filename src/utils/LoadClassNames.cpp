#include <yaml-cpp/yaml.h>
#include "utils/LoadClassNames.h"

std::vector<std::string> loadClassNames(const std::string& yaml_path)
{
    YAML::Node config = YAML::LoadFile(yaml_path);

    if (!config["names"])
        throw std::runtime_error("No 'names' field found.");

    YAML::Node names = config["names"];

    std::vector<std::string> classes(names.size());

    for (const auto& item : names)
    {
        int id = item.first.as<int>();
        classes[id] = item.second.as<std::string>();
    }

    return classes;
}