// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "ML-KEM",
    platforms: [
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "ML-KEM",
            targets: ["ML-KEM"]
        ),
        .executable(
            name: "MLKEMVectors",
            targets: ["MLKEMVectors"]
        ),
    ],
    targets: [
        .target(
            name: "ML-KEM",
            resources: [
                .copy("Resources/MLKEM.metal"),
            ]
        ),
        .executableTarget(
            name: "MLKEMVectors",
            dependencies: ["ML-KEM"]
        ),
        .testTarget(
            name: "ML-KEMTests",
            dependencies: ["ML-KEM"],
            exclude: ["Fixtures"]
        ),
    ]
)
