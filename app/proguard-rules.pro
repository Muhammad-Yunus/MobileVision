# Mobile Vision R8 / ProGuard Rules

# Preserve line numbers for readable crash reports without bloating bytecode
-keepattributes SourceFile,LineNumberTable
-renamesourcefileattribute SourceFile

# Kotlinx Serialization (Navigation routes, ModelManifest, FaceGalleryEntry)
-keepattributes *Annotation*,InnerClasses
-dontnote kotlinx.serialization.AnnotationsKt
-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class kotlinx.serialization.json.** {
    kotlinx.serialization.KSerializer serializer(...);
}
-keep,includedescriptorclasses class com.example.model.**$$serializer { *; }
-keepclassmembers class com.example.model.** {
    *** Companion;
}
-keep,includedescriptorclasses class com.example.MainActivity$*$$serializer { *; }
-keepclassmembers class com.example.MainActivity$* {
    *** Companion;
}

# LiteRT (2.3.0) & ONNX Runtime Mobile (1.24.3) JNI bindings
-keep class com.google.ai.edge.litert.** { *; }
-keep class ai.onnxruntime.** { *; }
-dontwarn com.google.ai.edge.litert.**
-dontwarn ai.onnxruntime.**
-dontwarn org.slf4j.**
