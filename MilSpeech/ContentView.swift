import SwiftUI

struct ContentView: View {
    @EnvironmentObject var speech: SpeechService
    @State private var text = "Xin chào! Mình là MilSpeech, trợ lý đọc văn bản tiếng Việt chạy hoàn toàn offline trên thiết bị của bạn."
    @State private var cloneName = ""

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Nhập văn bản cần đọc")
                            .font(.headline)
                        TextEditor(text: $text)
                            .frame(minHeight: 140)
                            .padding(8)
                            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))

                        HStack {
                            Text("Giọng đọc")
                                .font(.headline)
                            Spacer()
                            Picker("Giọng", selection: $speech.selectedVoice) {
                                ForEach(speech.voices, id: \.name) { v in
                                    Text(v.name).tag(v.name)
                                }
                                ForEach(speech.clonedVoices, id: \.name) { v in
                                    Text("🎙 " + v.name).tag(v.name)
                                }
                            }
                            .pickerStyle(.menu)
                            .disabled(speech.voices.isEmpty)
                        }

                        Divider()

                        // Voice cloning
                        Text("Nhân bản giọng")
                            .font(.headline)
                        Text("Thu âm 3–8 giây nói chuyện rõ ràng (nên dùng tai nghe để tránh tiếng vọng), rồi đặt tên và lưu.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                        HStack {
                            TextField("Tên giọng mới", text: $cloneName)
                                .textFieldStyle(.roundedBorder)
                            Button {
                                speech.toggleRecording()
                            } label: {
                                Label(speech.isRecording ? "Dừng \(Int(speech.recordSeconds))s" : "Thu âm",
                                      systemImage: speech.isRecording ? "stop.circle.fill" : "mic.fill")
                            }
                            .tint(speech.isRecording ? .red : .blue)
                        }
                        if speech.isRecording {
                            ProgressView(value: min(speech.recordSeconds / SpeechService.maxRecordSeconds, 1))
                        }
                        if let err = speech.cloneError {
                            Text(err).font(.footnote).foregroundStyle(.red)
                        }
                        HStack {
                            Button("Lưu giọng") { speech.enrollClone(name: cloneName) }
                                .buttonStyle(.borderedProminent)
                                .disabled(speech.recordedCount == 0 || speech.isRecording)
                            if !speech.clonedVoices.isEmpty {
                                Menu("Xóa giọng đã lưu") {
                                    ForEach(speech.clonedVoices, id: \.name) { v in
                                        Button(v.name, role: .destructive) { speech.deleteClone(v.name) }
                                    }
                                }
                            }
                            Spacer()
                        }
                    }
                    .padding()
                }

                if !speech.progressText.isEmpty {
                    Text(speech.progressText).font(.footnote).foregroundStyle(.secondary)
                }

                HStack(spacing: 24) {
                    Button {
                        speech.speak(text)
                    } label: {
                        Label("Đọc", systemImage: "speaker.wave.2.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(speech.state != .ready || text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                    Button {
                        speech.stop()
                    } label: {
                        Label("Dừng", systemImage: "stop.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.large)
                    .tint(.red)
                    .disabled(speech.state != .speaking)
                }
                .padding(.horizontal)
                .padding(.bottom, 24)
            }
            .navigationTitle("MilSpeech")
            .overlay {
                switch speech.state {
                case .loading:
                    ProgressView("Đang tải model…").padding().background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
                case .error(let m):
                    Text("Lỗi: \(m)").foregroundStyle(.red).padding()
                default:
                    EmptyView()
                }
            }
        }
    }
}
