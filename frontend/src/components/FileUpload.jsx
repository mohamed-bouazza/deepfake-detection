import React, { useState, useRef, useCallback } from 'react';
import ProgressBar from './ProgressBar';

const ALLOWED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp'];
const ALLOWED_VIDEO_TYPES = ['video/mp4', 'video/quicktime', 'video/x-msvideo', 'video/webm'];
const MAX_IMAGE_SIZE = 50 * 1024 * 1024; // 50MB
const MAX_VIDEO_SIZE = 500 * 1024 * 1024; // 500MB

export default function FileUpload({ onFileSelected, disabled }) {
  const [isDragging, setIsDragging] = useState(false);
  const [preview, setPreview] = useState(null);
  const [fileInfo, setFileInfo] = useState(null);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);

  const validateFile = useCallback((file) => {
    setError(null);

    const isImage = ALLOWED_IMAGE_TYPES.includes(file.type);
    const isVideo = ALLOWED_VIDEO_TYPES.includes(file.type);

    if (!isImage && !isVideo) {
      throw new Error('Invalid file type. Please upload an image or video.');
    }

    const maxSize = isImage ? MAX_IMAGE_SIZE : MAX_VIDEO_SIZE;
    if (file.size > maxSize) {
      const maxMB = maxSize / (1024 * 1024);
      throw new Error(`File too large. Maximum size is ${maxMB}MB.`);
    }

    return { isImage, isVideo };
  }, []);

  const handleFile = useCallback((file) => {
    try {
      const { isImage, isVideo } = validateFile(file);
      const fileType = isVideo ? 'video' : 'image';

      setFileInfo({
        name: file.name,
        size: file.size,
        type: fileType,
      });

      // Create preview
      const reader = new FileReader();
      reader.onload = (e) => {
        setPreview({
          url: e.target.result,
          type: fileType,
        });
      };
      reader.readAsDataURL(file);

      // Notify parent
      if (onFileSelected) {
        onFileSelected(file, fileType);
      }
    } catch (err) {
      setError(err.message);
      setPreview(null);
      setFileInfo(null);
    }
  }, [validateFile, onFileSelected]);

  const handleDragOver = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);

    const files = e.dataTransfer.files;
    if (files.length > 0) {
      handleFile(files[0]);
    }
  }, [handleFile]);

  const handleInputChange = useCallback((e) => {
    const files = e.target.files;
    if (files.length > 0) {
      handleFile(files[0]);
    }
  }, [handleFile]);

  const handleClick = useCallback(() => {
    if (!disabled) {
      fileInputRef.current?.click();
    }
  }, [disabled]);

  const clearFile = useCallback(() => {
    setPreview(null);
    setFileInfo(null);
    setError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  }, []);

  const formatFileSize = (bytes) => {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  };

  return (
    <div className="w-full">
      {/* Dropzone */}
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={handleClick}
        className={`
          relative border-2 border-dashed rounded-xl p-8 text-center cursor-pointer
          transition-all duration-200 ease-in-out
          ${isDragging
            ? 'border-blue-500 bg-blue-50'
            : 'border-gray-300 hover:border-blue-400 hover:bg-gray-50'
          }
          ${disabled ? 'opacity-50 cursor-not-allowed' : ''}
        `}
      >
        {preview ? (
          <div className="space-y-4">
            {/* Preview */}
            <div className="relative inline-block">
              {preview.type === 'image' ? (
                <img
                  src={preview.url}
                  alt="Preview"
                  className="max-h-48 max-w-full mx-auto rounded-lg shadow-md"
                />
              ) : (
                <video
                  src={preview.url}
                  className="max-h-48 max-w-full mx-auto rounded-lg shadow-md"
                  controls
                />
              )}
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  clearFile();
                }}
                className="absolute -top-2 -right-2 w-6 h-6 bg-red-500 text-white rounded-full flex items-center justify-center hover:bg-red-600 transition-colors"
              >
                &times;
              </button>
            </div>

            {/* File Info */}
            {fileInfo && (
              <div className="text-sm text-gray-600">
                <p className="font-medium truncate max-w-xs mx-auto">{fileInfo.name}</p>
                <p>{formatFileSize(fileInfo.size)} - {fileInfo.type}</p>
              </div>
            )}
          </div>
        ) : (
          <>
            {/* Upload Icon */}
            <div className="mb-4">
              <svg
                className="mx-auto h-12 w-12 text-gray-400"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={1.5}
                  d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"
                />
              </svg>
            </div>

            {/* Text */}
            <p className="text-gray-700 font-medium mb-1">
              {isDragging ? 'Drop your file here' : 'Drag and drop your file here'}
            </p>
            <p className="text-gray-500 text-sm mb-4">or click to browse</p>

            {/* Supported Formats */}
            <div className="flex flex-wrap justify-center gap-2 text-xs text-gray-400">
              <span className="px-2 py-1 bg-gray-100 rounded">JPG</span>
              <span className="px-2 py-1 bg-gray-100 rounded">PNG</span>
              <span className="px-2 py-1 bg-gray-100 rounded">WebP</span>
              <span className="px-2 py-1 bg-gray-100 rounded">MP4</span>
              <span className="px-2 py-1 bg-gray-100 rounded">MOV</span>
            </div>
          </>
        )}
      </div>

      {/* Hidden Input */}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*,video/*"
        onChange={handleInputChange}
        className="hidden"
        disabled={disabled}
      />

      {/* Error Message */}
      {error && (
        <div className="mt-3 p-3 bg-red-50 border border-red-200 rounded-lg text-red-700 text-sm">
          {error}
        </div>
      )}
    </div>
  );
}
