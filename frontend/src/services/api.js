import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_URL || '';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 300000, // 5 minutes for video processing
});

/**
 * Upload an image file
 * @param {File} file - The image file to upload
 * @param {function} onProgress - Progress callback
 * @returns {Promise} Upload response
 */
export const uploadImage = async (file, onProgress) => {
  const formData = new FormData();
  formData.append('file', file);

  const response = await api.post('/api/v1/upload/image', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    onUploadProgress: (progressEvent) => {
      if (onProgress) {
        const percent = Math.round((progressEvent.loaded * 100) / progressEvent.total);
        onProgress(percent);
      }
    },
  });

  return response.data;
};

/**
 * Upload a video file
 * @param {File} file - The video file to upload
 * @param {function} onProgress - Progress callback
 * @returns {Promise} Upload response
 */
export const uploadVideo = async (file, onProgress) => {
  const formData = new FormData();
  formData.append('file', file);

  const response = await api.post('/api/v1/upload/video', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    onUploadProgress: (progressEvent) => {
      if (onProgress) {
        const percent = Math.round((progressEvent.loaded * 100) / progressEvent.total);
        onProgress(percent);
      }
    },
  });

  return response.data;
};

/**
 * Analyze an uploaded image
 * @param {string} fileId - The uploaded file ID
 * @param {boolean} generateHeatmap - Whether to generate heatmap
 * @returns {Promise} Analysis results
 */
export const analyzeImage = async (fileId, generateHeatmap = true) => {
  const response = await api.post(
    `/api/v1/analyze/image/${fileId}`,
    null,
    {
      params: { generate_heatmap: generateHeatmap }
    }
  );
  return response.data;
};

/**
 * Analyze an uploaded video
 * @param {string} fileId - The uploaded file ID
 * @param {number} nFrames - Number of frames to analyze
 * @returns {Promise} Analysis results
 */
export const analyzeVideo = async (fileId, nFrames = 32) => {
  const response = await api.post(
    `/api/v1/analyze/video/${fileId}`,
    null,
    {
      params: { n_frames: nFrames }
    }
  );
  return response.data;
};

/**
 * Get heatmap for an image
 * @param {string} fileId - The file ID
 * @returns {Promise} Heatmap data
 */
export const getHeatmap = async (fileId) => {
  const response = await api.get(`/api/v1/analyze/heatmap/${fileId}`);
  return response.data;
};

/**
 * Delete an uploaded file
 * @param {string} fileId - The file ID to delete
 * @returns {Promise} Delete response
 */
export const deleteFile = async (fileId) => {
  const response = await api.delete(`/api/v1/upload/${fileId}`);
  return response.data;
};

/**
 * Health check
 * @returns {Promise} Health status
 */
export const healthCheck = async () => {
  const response = await api.get('/health');
  return response.data;
};

/**
 * Get API configuration
 * @returns {Promise} Configuration
 */
export const getConfig = async () => {
  const response = await api.get('/config');
  return response.data;
};

export default api;
