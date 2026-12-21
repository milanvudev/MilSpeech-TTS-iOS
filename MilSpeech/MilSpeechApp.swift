import SwiftUI

@main
struct MilSpeechApp: App {
    @StateObject private var speech = SpeechService()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(speech)
                .onAppear { speech.prewarm() }
        }
    }
}
