import React, { useState, useCallback } from 'react';
import FileUpload from './components/FileUpload';
import AnalysisResult from './components/AnalysisResult';
import VideoResults from './components/VideoResults';
import HeatmapViewer from './components/HeatmapViewer';
import ProgressBar from './components/ProgressBar';
import { uploadImage, uploadVideo, analyzeImage, analyzeVideo } from './services/api';

function App() {
  const [file, setFile] = useState(null);
  const [fileType, setFileType] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [heatmapVisible, setHeatmapVisible] = useState(false);
  const [currentHeatmap, setCurrentHeatmap] = useState(null);

  const handleFileSelected = useCallback((selectedFile, type) => {
    setFile(selectedFile);
    setFileType(type);
    setResult(null);
    setError(null);
  }, []);

  const handleAnalyze = useCallback(async () => {
    if (!file) return;

    setError(null);
    setUploading(true);
    setUploadProgress(0);

    try {
      // Upload file
      let uploadResponse;
      if (fileType === 'video') {
        uploadResponse = await uploadVideo(file, setUploadProgress);
      } else {
        uploadResponse = await uploadImage(file, setUploadProgress);
      }

      setUploading(false);
      setAnalyzing(true);

      // Analyze file
      let analysisResult;
      if (fileType === 'video') {
        analysisResult = await analyzeVideo(uploadResponse.file_id, 32);
      } else {
        analysisResult = await analyzeImage(uploadResponse.file_id, true);
      }

      setResult(analysisResult);
    } catch (err) {
      console.error('Analysis error:', err);
      setError(err.response?.data?.detail || err.message || 'Analysis failed');
    } finally {
      setUploading(false);
      setAnalyzing(false);
    }
  }, [file, fileType]);

  const handleShowHeatmap = useCallback((heatmap) => {
    setCurrentHeatmap(heatmap);
    setHeatmapVisible(true);
  }, []);

  const handleCloseHeatmap = useCallback(() => {
    setHeatmapVisible(false);
    setCurrentHeatmap(null);
  }, []);

  const handleReset = useCallback(() => {
    setFile(null);
    setFileType(null);
    setResult(null);
    setError(null);
    setUploadProgress(0);
  }, []);

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
      {/* Header */}
      <header className="py-6 px-4">
        <div className="max-w-6xl mx-auto">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-3">
              <div className="w-10 h-10 bg-gradient-to-r from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
                <svg className="w-6 h-6 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9.75 17L9 20l-1 1h8l-1-1-.75-3M3 13h18M5 17h14a2 2 0 002-2V5a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z" />
                </svg>
              </div>
              <div>
                <h1 className="text-2xl font-bold text-white">Deepfake Detection</h1>
                <p className="text-sm text-gray-400">AI-powered media authenticity analysis</p>
              </div>
            </div>
            {result && (
              <button
                onClick={handleReset}
                className="px-4 py-2 bg-white/10 text-white rounded-lg hover:bg-white/20 transition-colors"
              >
                New Analysis
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="py-8 px-4">
        <div className="max-w-6xl mx-auto">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
            {/* Upload Section */}
            <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 shadow-xl">
              <h2 className="text-xl font-semibold text-white mb-4">Upload Media</h2>
              <FileUpload
                onFileSelected={handleFileSelected}
                disabled={uploading || analyzing}
              />

              {/* Progress */}
              {uploading && (
                <div className="mt-4">
                  <ProgressBar
                    progress={uploadProgress}
                    label="Uploading..."
                    color="blue"
                  />
                </div>
              )}

              {analyzing && (
                <div className="mt-4 text-center">
                  <div className="inline-flex items-center space-x-2 text-white">
                    <svg className="animate-spin h-5 w-5" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                    </svg>
                    <span>Analyzing {fileType}...</span>
                  </div>
                </div>
              )}

              {/* Error */}
              {error && (
                <div className="mt-4 p-4 bg-red-500/20 border border-red-500/30 rounded-lg text-red-200">
                  {error}
                </div>
              )}

              {/* Analyze Button */}
              {file && !result && !uploading && !analyzing && (
                <button
                  onClick={handleAnalyze}
                  className="w-full mt-4 py-3 px-4 bg-gradient-to-r from-blue-500 to-purple-600 text-white font-semibold rounded-lg hover:from-blue-600 hover:to-purple-700 transition-all transform hover:scale-[1.02] shadow-lg"
                >
                  Analyze for Deepfakes
                </button>
              )}
            </div>

            {/* Results Section */}
            <div>
              {result ? (
                fileType === 'video' ? (
                  <VideoResults result={result} />
                ) : (
                  <AnalysisResult result={result} onShowHeatmap={handleShowHeatmap} />
                )
              ) : (
                <div className="bg-white/5 backdrop-blur-lg rounded-2xl p-8 text-center h-full flex flex-col items-center justify-center">
                  <svg className="w-16 h-16 text-gray-500 mb-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
                  </svg>
                  <h3 className="text-lg font-medium text-gray-400 mb-2">No Results Yet</h3>
                  <p className="text-gray-500 text-sm">
                    Upload an image or video to analyze it for deepfake content
                  </p>
                </div>
              )}
            </div>
          </div>

          {/* Info Section */}
          <div className="mt-12 grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="bg-white/5 backdrop-blur-lg rounded-xl p-5">
              <div className="w-10 h-10 bg-blue-500/20 rounded-lg flex items-center justify-center mb-3">
                <svg className="w-5 h-5 text-blue-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
                </svg>
              </div>
              <h3 className="text-white font-semibold mb-1">CNN Analysis</h3>
              <p className="text-gray-400 text-sm">
                EfficientNet-B4 deep learning model trained to detect spatial artifacts in manipulated images
              </p>
            </div>

            <div className="bg-white/5 backdrop-blur-lg rounded-xl p-5">
              <div className="w-10 h-10 bg-purple-500/20 rounded-lg flex items-center justify-center mb-3">
                <svg className="w-5 h-5 text-purple-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 12l3-3 3 3 4-4M8 21l4-4 4 4M3 4h18M4 4h16v12a1 1 0 01-1 1H5a1 1 0 01-1-1V4z" />
                </svg>
              </div>
              <h3 className="text-white font-semibold mb-1">Frequency Analysis</h3>
              <p className="text-gray-400 text-sm">
                DCT-based frequency domain analysis to detect GAN artifacts invisible to the human eye
              </p>
            </div>

            <div className="bg-white/5 backdrop-blur-lg rounded-xl p-5">
              <div className="w-10 h-10 bg-green-500/20 rounded-lg flex items-center justify-center mb-3">
                <svg className="w-5 h-5 text-green-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
                </svg>
              </div>
              <h3 className="text-white font-semibold mb-1">Visual Explanation</h3>
              <p className="text-gray-400 text-sm">
                GradCAM heatmaps show exactly which regions triggered the detection for transparency
              </p>
            </div>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="py-6 px-4 text-center text-gray-500 text-sm">
        <p>Deepfake Detection System - Powered by EfficientNet-B4 + DCT Analysis</p>
      </footer>

      {/* Heatmap Modal */}
      {heatmapVisible && (
        <HeatmapViewer heatmap={currentHeatmap} onClose={handleCloseHeatmap} />
      )}
    </div>
  );
}

export default App;
