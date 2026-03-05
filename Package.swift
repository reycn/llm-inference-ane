// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "ane-llm",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .library(name: "ANELLMServer", targets: ["ANELLMServer"]),
        .executable(name: "ane-llm", targets: ["ane-llm"]),
    ],
    targets: [
        .target(
            name: "ANELLMServer"
        ),
        .executableTarget(
            name: "ane-llm",
            dependencies: ["ANELLMServer"]
        ),
        .testTarget(
            name: "ANELLMServerTests",
            dependencies: ["ANELLMServer"]
        ),
    ]
)
