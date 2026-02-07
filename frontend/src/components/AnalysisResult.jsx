import React from 'react';

export default function AnalysisResult({ result, onShowHeatmap }) {
  if (!result) return null;

  const {
    is_deepfake,
    confidence,
    cnn_score,
    frequency_score,
    fusion_score,
    num_faces,
    processing_time_ms,
    heatmap,
  } = result;

  const formatPercent = (value) => `${(value * 100).toFixed(1)}%`;

  return (
    <div className="bg-white rounded-xl shadow-lg overflow-hidden">
      {/* Header with Verdict */}
      <div
        className={`p-6 text-white ${
          is_deepfake ? 'bg-gradient-to-r from-red-500 to-red-600' : 'bg-gradient-to-r from-green-500 to-green-600'
        }`}
      >
        <div className="flex items-center justify-between">
          <div>
            <div className="flex items-center space-x-2">
              {is_deepfake ? (
                <svg className="w-8 h-8" fill="currentColor" viewBox="0 0 20 20">
                  <path
                    fillRule="evenodd"
                    d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z"
                    clipRule="evenodd"
                  />
                </svg>
              ) : (
                <svg className="w-8 h-8" fill="currentColor" viewBox="0 0 20 20">
                  <path
                    fillRule="evenodd"
                    d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z"
                    clipRule="evenodd"
                  />
                </svg>
              )}
              <h2 className="text-2xl font-bold">
                {is_deepfake ? 'Likely Deepfake' : 'Likely Authentic'}
              </h2>
            </div>
            <p className="mt-1 opacity-90">
              Confidence: {formatPercent(confidence)}
            </p>
          </div>
          <div className="text-right">
            <div className="text-4xl font-bold">
              {formatPercent(fusion_score)}
            </div>
            <p className="text-sm opacity-75">Deepfake Score</p>
          </div>
        </div>
      </div>

      {/* Detailed Scores */}
      <div className="p-6 space-y-4">
        {/* CNN Score */}
        <div>
          <div className="flex justify-between mb-1">
            <span className="text-sm font-medium text-gray-600">CNN Analysis</span>
            <span className="text-sm font-bold text-gray-800">{formatPercent(cnn_score)}</span>
          </div>
          <div className="w-full bg-gray-200 rounded-full h-3">
            <div
              className={`h-3 rounded-full transition-all duration-500 ${
                cnn_score > 0.5 ? 'bg-red-500' : 'bg-green-500'
              }`}
              style={{ width: `${cnn_score * 100}%` }}
            />
          </div>
          <p className="text-xs text-gray-500 mt-1">
            EfficientNet-B4 spatial analysis
          </p>
        </div>

        {/* Frequency Score */}
        <div>
          <div className="flex justify-between mb-1">
            <span className="text-sm font-medium text-gray-600">Frequency Analysis</span>
            <span className="text-sm font-bold text-gray-800">{formatPercent(frequency_score)}</span>
          </div>
          <div className="w-full bg-gray-200 rounded-full h-3">
            <div
              className={`h-3 rounded-full transition-all duration-500 ${
                frequency_score > 0.5 ? 'bg-red-500' : 'bg-green-500'
              }`}
              style={{ width: `${frequency_score * 100}%` }}
            />
          </div>
          <p className="text-xs text-gray-500 mt-1">
            DCT-based frequency domain analysis
          </p>
        </div>

        {/* Divider */}
        <hr className="border-gray-200" />

        {/* Additional Info */}
        <div className="grid grid-cols-2 gap-4 text-sm">
          <div className="bg-gray-50 p-3 rounded-lg">
            <p className="text-gray-500">Faces Detected</p>
            <p className="text-lg font-semibold text-gray-800">{num_faces || 0}</p>
          </div>
          <div className="bg-gray-50 p-3 rounded-lg">
            <p className="text-gray-500">Processing Time</p>
            <p className="text-lg font-semibold text-gray-800">{processing_time_ms}ms</p>
          </div>
        </div>

        {/* Heatmap Button */}
        {heatmap && (
          <button
            onClick={() => onShowHeatmap && onShowHeatmap(heatmap)}
            className="w-full mt-4 py-3 px-4 bg-indigo-600 text-white font-medium rounded-lg hover:bg-indigo-700 transition-colors flex items-center justify-center space-x-2"
          >
            <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" />
            </svg>
            <span>View Detection Heatmap</span>
          </button>
        )}
      </div>
    </div>
  );
}
