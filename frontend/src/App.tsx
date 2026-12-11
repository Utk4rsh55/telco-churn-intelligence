import { useEffect, useState } from 'react'
import {
  Activity,
  BarChart3,
  Box,
  ClipboardList,
  FileSpreadsheet,
  Menu,
  SlidersHorizontal,
  X,
} from 'lucide-react'
import { fetchCustomerUniverse, fetchHealth, fetchMetrics } from './api'
import { BatchScoringView } from './components/BatchScoringView'
import { CustomerRiskUniverse3D } from './components/CustomerRiskUniverse3D'
import { FeedbackMonitoringView } from './components/FeedbackMonitoringView'
import { ModelDiagnosticsView } from './components/ModelDiagnosticsView'
import { SingleCustomerSimulator } from './components/SingleCustomerSimulator'
import type { HealthResponse, MetricsResponse, UniverseCustomer, UniverseResponse } from './types'

type NavTab = 'universe' | 'simulator' | 'batch' | 'diagnostics' | 'feedback'

const NAV_ITEMS: Array<{
  id: NavTab
  label: string
  subtitle: string
  icon: typeof Box
}> = [
  {
    id: 'universe',
    label: '3D Risk Universe',
    subtitle: 'Interactive customer space',
    icon: Box,
  },
  {
    id: 'simulator',
    label: 'Predict & What-If',
    subtitle: 'SHAP drivers & simulation',
    icon: SlidersHorizontal,
  },
  {
    id: 'batch',
    label: 'Batch CSV Scoring',
    subtitle: 'Bulk upload & export',
    icon: FileSpreadsheet,
  },
  {
    id: 'diagnostics',
    label: 'Model & Fairness',
    subtitle: 'CV, cost & segment parity',
    icon: BarChart3,
  },
  {
    id: 'feedback',
    label: 'Outcome Feedback',
    subtitle: 'Post-prediction log',
    icon: ClipboardList,
  },
]

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('universe')
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null)
  const [universe, setUniverse] = useState<UniverseResponse | null>(null)
  const [universeLimit, setUniverseLimit] = useState(250)
  const [universeLoading, setUniverseLoading] = useState(true)
  const [apiError, setApiError] = useState<string | null>(null)
  const [seedCustomer, setSeedCustomer] = useState<UniverseCustomer | null>(null)

  const refreshHealth = async () => {
    try {
      const h = await fetchHealth()
      setHealth(h)
      setApiError(null)
    } catch (err) {
      setHealth(null)
      setApiError(err instanceof Error ? err.message : 'Backend unavailable')
    }
  }

  useEffect(() => {
    void refreshHealth()
    void fetchMetrics()
      .then((m) => setMetrics(m))
      .catch((err) => setApiError(err instanceof Error ? err.message : 'Unable to load metrics'))
  }, [])

  useEffect(() => {
    let active = true
    setUniverseLoading(true)
    void fetchCustomerUniverse(universeLimit)
      .then((res) => {
        if (active) {
          setUniverse(res)
          setApiError(null)
        }
      })
      .catch((err) => {
        if (active) {
          setApiError(err instanceof Error ? err.message : 'Unable to load customer universe')
        }
      })
      .finally(() => {
        if (active) setUniverseLoading(false)
      })
    return () => {
      active = false
    }
  }, [universeLimit])

  const handleOpenInSimulator = (customer: UniverseCustomer) => {
    setSeedCustomer(customer)
    setActiveTab('simulator')
  }

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between p-5">
      <div>
        <div className="border-b border-borderWarm pb-4">
          <div className="text-[11px] font-semibold uppercase tracking-widest text-mocha">
            Retention Analytics
          </div>
          <h1 className="mt-1 font-serif text-xl font-semibold leading-snug text-espresso">
            Telco Churn &amp; Retention Intelligence
          </h1>
          <p className="mt-1.5 text-xs leading-relaxed text-slateWarm">
            Cost-calibrated churn risk scoring, SHAP attribution, and retention simulation.
          </p>
        </div>

        <nav className="mt-5 space-y-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const isActive = activeTab === item.id
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setActiveTab(item.id)
                  setMobileMenuOpen(false)
                }}
                className={`flex w-full items-start gap-3 rounded-xl px-3.5 py-2.5 text-left transition ${
                  isActive
                    ? 'border border-mocha/30 bg-white text-espresso shadow-warm'
                    : 'text-slateWarm hover:bg-white/60 hover:text-espresso'
                }`}
              >
                <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${isActive ? 'text-mocha' : 'text-slateWarm'}`} />
                <div>
                  <div className="text-xs font-semibold">{item.label}</div>
                  <div className="text-[11px] text-slateWarm">{item.subtitle}</div>
                </div>
              </button>
            )
          })}
        </nav>
      </div>

      <div className="mt-6 rounded-xl border border-borderWarm bg-white/80 p-3.5 text-xs">
        <div className="font-semibold text-espresso">Model &amp; Cost Policy</div>
        <div className="mt-1 space-y-1 text-[11px] text-slateWarm">
          <div>Estimator: {health?.estimator_name ?? '—'}</div>
          <div>Explainer: {health?.explainer_type ?? '—'}</div>
          <div>Threshold: {health ? health.optimal_threshold.toFixed(2) : '—'}</div>
          <div>Policy: $65 missed churn / $15 offer</div>
        </div>
      </div>
    </div>
  )

  return (
    <div className="min-h-screen bg-ivory text-espresso lg:flex">
      {/* Desktop Sidebar */}
      <aside className="hidden w-72 shrink-0 border-r border-borderWarm bg-sand lg:block">
        <div className="sticky top-0 h-screen overflow-y-auto">{sidebarContent}</div>
      </aside>

      {/* Mobile Sidebar Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="w-72 border-r border-borderWarm bg-sand shadow-xl">
            <div className="flex justify-end px-4 pt-3">
              <button
                type="button"
                aria-label="Close navigation"
                onClick={() => setMobileMenuOpen(false)}
                className="rounded-lg p-1.5 text-espresso hover:bg-white/60"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            {sidebarContent}
          </div>
          <div
            className="flex-1 bg-espresso/20"
            onClick={() => setMobileMenuOpen(false)}
          />
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-borderWarm bg-ivory/95 px-4 py-3 backdrop-blur-sm sm:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-lg border border-borderWarm bg-white p-1.5 text-espresso lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div>
              <div className="text-xs font-medium text-slateWarm">
                Telco Customer Churn &amp; Retention Intelligence
              </div>
              <div className="text-[11px] text-slateWarm">
                Dataset: {health ? `${health.dataset_row_count.toLocaleString()} customers` : 'Connecting...'} ·{' '}
                Feedback entries: {health ? health.feedback_count : 0}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-full border border-borderWarm bg-white px-3 py-1.5 text-xs shadow-warm">
            <Activity
              className={`h-3.5 w-3.5 ${health?.status === 'ok' ? 'text-sage' : 'text-crimsonSoft'}`}
            />
            <span className="font-medium text-espresso">
              {health?.status === 'ok'
                ? `API Online (${health.estimator_name})`
                : 'API Disconnected'}
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-8">
          {apiError && !health && (
            <div className="mb-6 rounded-xl border border-crimsonSoft/40 bg-crimsonSoft/10 px-4 py-3 text-xs text-crimsonSoft">
              Backend connection notice: {apiError}. Start FastAPI with{' '}
              <code>.venv\Scripts\uvicorn api.main:app --reload</code>.
            </div>
          )}

          {activeTab === 'universe' && (
            <CustomerRiskUniverse3D
              metrics={metrics}
              universe={universe}
              loading={universeLoading}
              limit={universeLimit}
              onLimitChange={setUniverseLimit}
              onNavigateToSimulator={handleOpenInSimulator}
            />
          )}
          {activeTab === 'simulator' && <SingleCustomerSimulator seedCustomer={seedCustomer} />}
          {activeTab === 'batch' && <BatchScoringView />}
          {activeTab === 'diagnostics' && <ModelDiagnosticsView metrics={metrics} />}
          {activeTab === 'feedback' && (
            <FeedbackMonitoringView onFeedbackRecorded={() => void refreshHealth()} />
          )}
        </main>
      </div>
    </div>
  )
}

export default App
