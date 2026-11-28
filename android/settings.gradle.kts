pluginManagement {
    // LiteRT 2.3.2 publica metadatos Kotlin 2.4. R8 9.1.29 es el mínimo
    // compatible, siguiendo https://developer.android.com/build/kotlin-support
    // y la sustitución oficial descrita en https://r8.googlesource.com/r8/.
    buildscript {
        repositories {
            google(); mavenCentral()
            maven {
                url = uri("https://storage.googleapis.com/r8-releases/raw")
                content { includeModule("com.android.tools", "r8") }
            }
        }
        dependencies { classpath("com.android.tools:r8:9.1.29") }
    }
    repositories { google(); mavenCentral(); gradlePluginPortal() }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories { google(); mavenCentral() }
}
rootProject.name = "MiradaBovina"
include(":app")

