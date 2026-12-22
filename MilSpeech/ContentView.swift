import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @EnvironmentObject var speech: SpeechService
    @State private var text = "Xin chào! Mình là MilSpeech, trợ lý đọc văn bản tiếng Việt chạy hoàn toàn offline trên thiết bị của bạn."
    @State private var cloneName = ""
    @State private var showTextPicker = false
    @State private var showAudioPicker = false
    @State private var importError: String?

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        HStack {
                            Text("Nhập văn bản cần đọc")
                                .font(.headline)
                            Spacer()
                            Button {
                                showTextPicker = true
                            } label: {
                                Label("File .txt", systemImage: "doc.text")
                                    .font(.footnote)
                            }
                        }
                        if let err = importError {
                            Text(err).font(.footnote).foregroundStyle(.red)
                        }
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
                        HStack {
                            Button {
                                showAudioPicker = true
                            } label: {
                                Label("Chọn file audio…", systemImage: "waveform")
                                    .font(.footnote)
                            }
                            Text("mp3/m4a/wav, tối đa 1 phút")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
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

                HStack(spacing: 16) {
                    Button {
                        speech.exportSpeech(text)
                    } label: {
                        Label("Xuất file", systemImage: "square.and.arrow.down")
                    }
                    .buttonStyle(.bordered)
                    .disabled(speech.state == .loading || text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                    if let url = speech.exportedURL {
                        ShareLink(item: url) {
                            Label("Chia sẻ", systemImage: "square.and.arrow.up")
                        }
                        .buttonStyle(.borderedProminent)
                    }
                    Spacer()
                }
                .padding(.horizontal)
                .padding(.bottom, 24)

                Text("MilSpeech v\(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?")")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
            .navigationTitle("MilSpeech")
            .fileImporter(isPresented: $showTextPicker, allowedContentTypes: [.content]) { result in
                switch result {
                case .success(let url):
                    let scoped = url.startAccessingSecurityScopedResource()
                    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                    if let s = try? String(contentsOf: url, encoding: .utf8) {
                        text = s
                        importError = nil
                    } else {
                        importError = "Không đọc được file — chỉ hỗ trợ văn bản UTF-8."
                    }
                case .failure(let err):
                    importError = "Chọn file thất bại: \(err.localizedDescription)"
                }
            }
            .fileImporter(isPresented: $showAudioPicker, allowedContentTypes: [.content]) { result in
                switch result {
                case .success(let url):
                    speech.importVoiceFile(url)
                case .failure(let err):
                    speech.cloneError = "Chọn file thất bại: \(err.localizedDescription)"
                }
            }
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
