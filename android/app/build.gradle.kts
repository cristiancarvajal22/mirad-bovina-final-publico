import groovy.json.JsonSlurper
import java.security.MessageDigest

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "bo.edu.miradabovina"
    compileSdk = 35
    defaultConfig {
        applicationId = "bo.edu.miradabovina"
        minSdk = 26
        targetSdk = 35
        versionCode = 3
        versionName = "0.1.2"
        ndk { abiFilters += listOf("armeabi-v7a", "arm64-v8a", "x86_64") }
    }
    buildTypes {
        release { isMinifyEnabled = false }
    }
    buildFeatures { compose = true; buildConfig = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    androidResources { noCompress += "tflite" }
    packaging { resources.excludes += "/META-INF/{AL2.0,LGPL2.1}" }
    sourceSets["test"].resources.srcDir("../../contracts")
}

kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.03.01"))
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.9.0")
    implementation("androidx.exifinterface:exifinterface:1.4.0")
    implementation("com.google.ai.edge.litert:litert:2.3.2")
    debugImplementation("androidx.compose.ui:ui-tooling")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250107")
}

val verifyModels by tasks.registering {
    group = "verification"
    description = "Impide publicar una aplicación sin pesos reales y evaluados."
    doLast {
        val folder = file("src/main/assets/models")
        val metadata = folder.resolve("metadata.json")
        check(metadata.isFile) { "Faltan los modelos: ejecuta Colab y tools/android/install_models.py antes de generar release." }
        val spec = JsonSlurper().parse(metadata) as Map<*, *>
        check((spec["schema_version"] as Number).toInt() == 1)
        for (task in listOf("classifier", "detector")) {
            val model = spec[task] as Map<*, *>
            val expectedName = if (task == "classifier") "classifier.tflite" else "lsd_detector.tflite"
            check(model["file"] == expectedName)
            val bytes = folder.resolve(expectedName).readBytes()
            check(bytes.size > 8 && String(bytes.copyOfRange(4, 8), Charsets.US_ASCII) == "TFL3")
            val digest = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
            check(digest == model["sha256"]) { "La huella de $expectedName no coincide." }
            val evaluation = (spec["evaluations"] as Map<*, *>)[task] as Map<*, *>
            check(evaluation["split"] == "test" && (evaluation["samples"] as Number).toInt() > 0)
        }
    }
}
tasks.matching { it.name == "preReleaseBuild" }.configureEach { dependsOn(verifyModels) }

