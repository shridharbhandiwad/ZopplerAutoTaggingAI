# API Contract Documentation

## External Algorithm API Contract

This document defines the interface contract for integrating external radar processing algorithms with the pipeline.

### Base URL

```
https://api.example.com/v1
```

### Authentication

All requests require Bearer token authentication:

```http
Authorization: Bearer <YOUR_API_KEY>
```

---

## Endpoints

### 1. Compute Intermediate Outputs

Process radar data and return intermediate algorithm outputs.

**Endpoint**: `POST /v1/compute-intermediate`

**Request Body**:

```json
{
  "sortie_id": "string",           // Sortie identifier
  "sample_id": "string",           // Unique sample ID (UUID)
  "input_type": "string",          // Type of input data
  "input_reference": "string",     // Path or URL to input data
  "parameters": {                  // Algorithm parameters
    "stft_nfft": 1024,
    "cfar_threshold": 1.5,
    "detection_threshold_db": 10.0
  }
}
```

**Input Types**:
- `iq_window`: IQ sample window
- `spectrogram`: Spectrogram image
- `range_doppler_map`: Range-Doppler map
- `feature_vector`: Extracted features

**Response**:

```json
{
  "sample_id": "string",           // Echo of request sample_id
  "status": "ok" | "error",        // Processing status
  "detections": [                  // Array of detections
    {
      "range_bin": 120,
      "doppler_bin": -3,
      "azimuth": 45.0,
      "elevation": 10.0,
      "amplitude": 15.2,
      "snr": 8.5,
      "confidence": 0.87
    }
  ],
  "rd_map_ref": "string",          // Path to Range-Doppler map (optional)
  "metadata": {
    "processing_time_ms": 120,
    "algorithm_version": "1.0.0",
    "parameters_used": {...}
  },
  "error_message": "string"        // Only present if status is "error"
}
```

**Status Codes**:
- `200 OK`: Success
- `400 Bad Request`: Invalid input
- `401 Unauthorized`: Missing or invalid API key
- `429 Too Many Requests`: Rate limit exceeded
- `500 Internal Server Error`: Processing failed

---

### 2. Batch Processing

Process multiple samples in a single request.

**Endpoint**: `POST /v1/compute-batch`

**Request Body**:

```json
{
  "requests": [
    {
      "sortie_id": "string",
      "sample_id": "string",
      "input_type": "string",
      "input_reference": "string",
      "parameters": {...}
    },
    // ... more requests
  ]
}
```

**Response**:

```json
{
  "results": [
    {
      // Same as single compute-intermediate response
    }
  ],
  "count": 10,
  "processing_time_ms": 1200
}
```

---

### 3. Health Check

Check API availability.

**Endpoint**: `GET /health`

**Response**:

```json
{
  "status": "healthy",
  "timestamp": "2025-11-01T12:00:00Z"
}
```

---

### 4. API Information

Get API capabilities and version.

**Endpoint**: `GET /info`

**Response**:

```json
{
  "name": "Radar Algorithm API",
  "version": "1.0.0",
  "capabilities": [
    "cfar",
    "detection",
    "tracking",
    "classification"
  ],
  "endpoints": [
    "/v1/compute-intermediate",
    "/v1/compute-batch"
  ],
  "rate_limit": {
    "requests_per_second": 10,
    "burst_limit": 50
  }
}
```

---

## Rate Limiting

- **Default**: 10 requests per second
- **Burst**: Up to 50 requests
- **Headers**:
  ```
  X-RateLimit-Limit: 10
  X-RateLimit-Remaining: 7
  X-RateLimit-Reset: 1609459200
  ```

---

## Error Responses

All error responses follow this format:

```json
{
  "error": "string",               // Error type
  "message": "string",             // Human-readable message
  "code": "string",                // Error code
  "details": {...}                 // Additional context (optional)
}
```

**Common Error Codes**:
- `INVALID_INPUT`: Malformed request
- `MISSING_FIELD`: Required field missing
- `PROCESSING_FAILED`: Algorithm execution failed
- `RATE_LIMIT_EXCEEDED`: Too many requests
- `AUTHENTICATION_FAILED`: Invalid API key

---

## Data Format Specifications

### IQ Window Format

Binary file containing complex IQ samples:
- Format: `complex64` (8 bytes per sample)
- Byte order: Little endian
- Structure: Interleaved I/Q

### Range-Doppler Map Format

NumPy array saved as `.npy`:
- Shape: `(num_range_bins, num_doppler_bins)`
- Dtype: `float32`
- Units: dB

### Spectrogram Format

Either:
1. NumPy array (`.npy`): `(freq_bins, time_bins)`, dtype `float32`
2. PNG image: grayscale, 8-bit

---

## Example Usage

### Python Client

```python
from radar_pipeline.api_client import AlgorithmAPIClient

# Initialize client
client = AlgorithmAPIClient(
    base_url='https://api.example.com',
    api_key='your-api-key',
    timeout=30
)

# Single request
response = client.compute_intermediate(
    sortie_id='SRT-001',
    sample_id='uuid-1234',
    input_type='iq_window',
    input_reference='/data/iq/sample.bin',
    parameters={
        'stft_nfft': 1024,
        'cfar_threshold': 1.5
    }
)

# Batch request
batch_requests = [...]
results = client.compute_batch(batch_requests)
```

### cURL

```bash
curl -X POST https://api.example.com/v1/compute-intermediate \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "sortie_id": "SRT-001",
    "sample_id": "uuid-1234",
    "input_type": "iq_window",
    "input_reference": "/data/iq/sample.bin",
    "parameters": {
      "stft_nfft": 1024,
      "cfar_threshold": 1.5
    }
  }'
```

---

## Integration Workflow

1. **Parse radar data** using pipeline parsers
2. **Extract features** or prepare input data
3. **Call API** with input reference
4. **Store API response** in feature store
5. **Merge API outputs** with extracted features
6. **Train/infer** using combined features

---

## SLA and Support

- **Uptime**: 99.9%
- **Latency**: p50 < 100ms, p99 < 500ms
- **Support**: support@example.com
- **Status Page**: https://status.api.example.com

---

## Changelog

### v1.0.0 (2025-11-01)
- Initial API release
- Support for CFAR detection
- Range-Doppler map generation

---

For mock server implementation, see `radar_pipeline/api_client/mock_server.py`.
