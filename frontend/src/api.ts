import type {
  BatchPredictResponse,
  CustomerProfile,
  FeedbackListResponse,
  HealthResponse,
  MetricsResponse,
  PredictResponse,
  SimulateResponse,
  UniverseResponse,
} from './types'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? ''

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init)
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const errBody = await response.json()
      if (typeof errBody?.detail === 'string') {
        message = errBody.detail
      } else if (Array.isArray(errBody?.detail)) {
        message = errBody.detail.map((item: { msg?: string }) => item.msg ?? 'Validation error').join('; ')
      }
    } catch {
      // keep default status message
    }
    throw new Error(message)
  }
  return (await response.json()) as T
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health')
}

export function fetchMetrics(): Promise<MetricsResponse> {
  return requestJson<MetricsResponse>('/api/metrics')
}

export function fetchCustomerUniverse(limit = 250): Promise<UniverseResponse> {
  return requestJson<UniverseResponse>(`/api/customers/universe?limit=${limit}`)
}

export function predictSingleCustomer(profile: CustomerProfile): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(profile),
  })
}

export function simulateCustomerWhatIf(
  baseline: CustomerProfile,
  modified: Partial<CustomerProfile>,
): Promise<SimulateResponse> {
  return requestJson<SimulateResponse>('/api/simulate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ baseline, modified }),
  })
}

export function predictBatchCsv(file: File): Promise<BatchPredictResponse> {
  const formData = new FormData()
  formData.append('file', file)
  return requestJson<BatchPredictResponse>('/api/predict-batch', {
    method: 'POST',
    body: formData,
  })
}

export function fetchFeedbackLog(): Promise<FeedbackListResponse> {
  return requestJson<FeedbackListResponse>('/api/feedback')
}

export function submitFeedbackEntry(payload: {
  customer_label: string
  predicted_probability: number
  observed_churned: boolean
  notes: string
}): Promise<{ status: string; total_feedback_count: number }> {
  return requestJson('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}
