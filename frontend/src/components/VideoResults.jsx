import React from 'react';

export default function VideoResults({ result }) {
  if (!result) return null;

  const {
    is_deepfake,
    confidence,
    cnn_score,
    frequency_score,
    frame_results,
    total_frames_analyzed,
    most_suspicious_frame,
    processing_time_ms,
  } = result;

  const formatPercent = (value) => `${(value * 100).toFixed(1)}%`;

  // Get score color
  const getScoreColor = (score) => {
    if (score > 0.7) return 'bg-red-500';
    if (score > 0.5) return 'bg-orange-500';
    if (score > 0.3) return 'bg-yellow-500';
    return 'bg-green-500';
  };

  return (
    <div className="bg-white rounded-xl shadow-lg overflow-hidden">
      {/* Header */}
      <div
        className={`p-6 text-white ${
          is_deepfake ? 'bg-gradient-to-r from-red-500 to-red-600' : 'bg-gradient-to-r from-green-500 to-green-600'
        }`}
      >
        <div className="flex items-center justify-between">
          <div>
            <div className="flex items-center space-x-2">
              <svg className="w-6 h-6" fill="currentColor" viewBox="0 0 20 20">
                <path d="M2 6a2 2 0 012-2h6a2 2 0 012 2v8a2 2 0 01-2 2H4a2 2 0 01-2-2V6zm12.553 1.106A1 1 0 0014 8v4a1 1 0 00.553.894l2 1A1 1 0 0018 13V7a1 1 0 00-1.447-.894l-2 1z" />
              </svg>
              <h2 className="text-xl font-bold">
                Video Analysis: {is_deepfake ? 'Likely Deepfake' : 'Likely Authentic'}
              </h2>
            </div>
            <p className="mt-1 opacity-90">
              Analyzed {total_frames_analyzed} frames
            </p>
          </div>
          <div className="text-right">
            <div className="text-3xl font-bold">{formatPercent(confidence)}</div>
            <p className="text-sm opacity-75">Confidence</p>
          </div>
        </div>
      </div>

      {/* Overall Scores */}
      <div className="p-6 space-y-4">
        <div className="grid grid-cols-2 gap-4">
          <div>
            <p className="text-sm text-gray-600 mb-1">Average CNN Score</p>
            <div className="flex items-center space-x-2">
              <div className="flex-1 bg-gray-200 rounded-full h-2">
                <div
                  className={`h-2 rounded-full ${getScoreColor(cnn_score)}`}
                  style={{ width: `${cnn_score * 100}%` }}
                />
              </div>
              <span className="text-sm font-semibold">{formatPercent(cnn_score)}</span>
            </div>
          </div>
          <div>
            <p className="text-sm text-gray-600 mb-1">Average Frequency Score</p>
            <div className="flex items-center space-x-2">
              <div className="flex-1 bg-gray-200 rounded-full h-2">
                <div
                  className={`h-2 rounded-full ${getScoreColor(frequency_score)}`}
                  style={{ width: `${frequency_score * 100}%` }}
                />
              </div>
              <span className="text-sm font-semibold">{formatPercent(frequency_score)}</span>
            </div>
          </div>
        </div>

        {/* Processing Info */}
        <div className="flex items-center justify-between text-sm text-gray-500 py-2 border-t">
          <span>Most suspicious: Frame #{most_suspicious_frame}</span>
          <span>Processing time: {(processing_time_ms / 1000).toFixed(1)}s</span>
        </div>

        {/* Frame Results Grid */}
        <div>
          <h4 className="text-sm font-semibold text-gray-700 mb-3">Frame-by-Frame Analysis</h4>
          <div className="grid grid-cols-8 gap-1">
            {frame_results.map((frame) => {
              const fusionScore = 0.6 * frame.cnn_score + 0.4 * frame.frequency_score;
              return (
                <div
                  key={frame.frame_idx}
                  className={`relative group aspect-square rounded cursor-pointer transition-transform hover:scale-110 ${getScoreColor(fusionScore)}`}
                  title={`Frame ${frame.frame_idx}: ${formatPercent(fusionScore)}`}
                >
                  <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 bg-black bg-opacity-50 rounded transition-opacity">
                    <span className="text-white text-xs font-bold">
                      {frame.frame_idx}
                    </span>
                  </div>
                  {frame.frame_idx === most_suspicious_frame && (
                    <div className="absolute -top-1 -right-1 w-3 h-3 bg-yellow-400 rounded-full border-2 border-white" />
                  )}
                </div>
              );
            })}
          </div>
          <div className="flex items-center justify-center space-x-4 mt-3 text-xs text-gray-500">
            <div className="flex items-center space-x-1">
              <div className="w-3 h-3 bg-green-500 rounded"></div>
              <span>Real</span>
            </div>
            <div className="flex items-center space-x-1">
              <div className="w-3 h-3 bg-yellow-500 rounded"></div>
              <span>Uncertain</span>
            </div>
            <div className="flex items-center space-x-1">
              <div className="w-3 h-3 bg-red-500 rounded"></div>
              <span>Fake</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
