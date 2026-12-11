import React, { useMemo, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { Grid, Html, Line, OrbitControls, Text } from '@react-three/drei'
import * as THREE from 'three'
import {
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
  Cell,
} from 'recharts'
import { RotateCcw, SlidersHorizontal, Sparkles } from 'lucide-react'
import type { MetricsResponse, RiskTier, UniverseCustomer, UniverseResponse } from '../types'

interface Props {
  metrics: MetricsResponse | null
  universe: UniverseResponse | null
  loading: boolean
  limit: number
  onLimitChange: (limit: number) => void
  onNavigateToSimulator?: (customer: UniverseCustomer) => void
}

const RISK_COLORS: Record<RiskTier, string> = {
  Low: '#588157',
  Medium: '#D4A373',
  High: '#BC4749',
}

class WebGLErrorBoundary extends React.Component<
  { fallback: React.ReactNode; children: React.ReactNode },
  { hasError: boolean }
> {
  constructor(props: { fallback: React.ReactNode; children: React.ReactNode }) {
    super(props)
    this.state = { hasError: false }
  }

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true }
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback
    }
    return this.props.children
  }
}

function CustomerOrb({
  customer,
  selected,
  hovered,
  onSelect,
  onHover,
}: {
  customer: UniverseCustomer
  selected: boolean
  hovered: boolean
  onSelect: (c: UniverseCustomer) => void
  onHover: (c: UniverseCustomer | null) => void
}) {
  const color = RISK_COLORS[customer.risk_tier]
  const scale = selected ? 1.65 : hovered ? 1.4 : 1.0

  return (
    <mesh
      position={[customer.coords.x, customer.coords.y, customer.coords.z]}
      scale={scale}
      onClick={(e) => {
        e.stopPropagation()
        onSelect(customer)
      }}
      onPointerOver={(e) => {
        e.stopPropagation()
        document.body.style.cursor = 'pointer'
        onHover(customer)
      }}
      onPointerOut={() => {
        document.body.style.cursor = 'auto'
        onHover(null)
      }}
    >
      <sphereGeometry args={[0.105, 18, 18]} />
      <meshStandardMaterial
        color={color}
        roughness={0.38}
        metalness={0.05}
        emissive={selected ? color : '#000000'}
        emissiveIntensity={selected ? 0.35 : 0}
      />
      {(hovered || selected) && (
        <Html distanceFactor={10} position={[0, 0.24, 0]} style={{ pointerEvents: 'none' }}>
          <div className="min-w-[190px] rounded-lg border border-borderWarm bg-white/95 px-3 py-2 text-xs text-espresso shadow-warm">
            <div className="flex items-center justify-between gap-2 font-semibold">
              <span>{customer.customerID}</span>
              <span
                className="rounded-full px-1.5 py-0.5 text-[10px] font-semibold text-white"
                style={{ backgroundColor: color }}
              >
                {customer.risk_tier}
              </span>
            </div>
            <div className="mt-1 space-y-0.5 text-[11px] text-slateWarm">
              <div>Churn Prob: {(customer.churn_probability * 100).toFixed(1)}%</div>
              <div>
                Tenure: {customer.tenure} mo · ${customer.MonthlyCharges.toFixed(0)}/mo
              </div>
              <div>{customer.Contract}</div>
            </div>
          </div>
        </Html>
      )}
    </mesh>
  )
}

function RiskUniverseScene({
  customers,
  optimalThreshold,
  selectedCustomer,
  hoveredCustomer,
  onSelect,
  onHover,
}: {
  customers: UniverseCustomer[]
  optimalThreshold: number
  selectedCustomer: UniverseCustomer | null
  hoveredCustomer: UniverseCustomer | null
  onSelect: (c: UniverseCustomer) => void
  onHover: (c: UniverseCustomer | null) => void
}) {
  const thresholdY = optimalThreshold * 4.5

  return (
    <>
      <color attach="background" args={['#FAF8F3']} />
      <ambientLight intensity={0.9} />
      <directionalLight position={[8, 12, 6]} intensity={0.95} color="#FFF8EE" />
      <directionalLight position={[-6, 4, -5]} intensity={0.35} color="#F1ECE1" />

      <Grid
        args={[9, 9]}
        cellSize={1}
        cellThickness={0.55}
        cellColor="#E5DEC9"
        sectionSize={2}
        sectionThickness={1}
        sectionColor="#D6CCB4"
        fadeDistance={24}
        position={[0, 0, 0]}
      />

      {/* Decision threshold plane */}
      <mesh position={[0, thresholdY, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[8.2, 8.2]} />
        <meshStandardMaterial
          color="#9C6644"
          transparent
          opacity={0.09}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <Line
        points={[
          [-4.1, thresholdY, -4.1],
          [4.1, thresholdY, -4.1],
          [4.1, thresholdY, 4.1],
          [-4.1, thresholdY, 4.1],
          [-4.1, thresholdY, -4.1],
        ]}
        color="#9C6644"
        lineWidth={1}
        dashed
        dashSize={0.2}
        gapSize={0.15}
      />

      {/* X, Y, Z Axis Lines */}
      <Line points={[[-4.2, 0, -4.2], [4.4, 0, -4.2]]} color="#6E6259" lineWidth={1.2} />
      <Line points={[[-4.2, 0, -4.2], [-4.2, 4.7, -4.2]]} color="#6E6259" lineWidth={1.2} />
      <Line points={[[-4.2, 0, -4.2], [-4.2, 0, 4.4]]} color="#6E6259" lineWidth={1.2} />

      <Text position={[0, -0.25, -4.35]} fontSize={0.22} color="#6E6259" anchorX="center">
        Tenure (0 → 72 mo)
      </Text>
      <Text position={[-4.3, 4.85, -4.2]} fontSize={0.22} color="#6E6259" anchorX="left">
        Churn Probability (0% → 100%)
      </Text>
      <Text
        position={[-4.45, -0.25, 0]}
        rotation={[0, Math.PI / 2, 0]}
        fontSize={0.22}
        color="#6E6259"
        anchorX="center"
      >
        Monthly Charges ($18 → $119)
      </Text>
      <Text position={[3.9, thresholdY + 0.16, -4.1]} fontSize={0.18} color="#9C6644" anchorX="right">
        {`Cost Threshold (${(optimalThreshold * 100).toFixed(0)}%)`}
      </Text>

      {customers.map((customer) => (
        <CustomerOrb
          key={customer.customerID}
          customer={customer}
          selected={selectedCustomer?.customerID === customer.customerID}
          hovered={hoveredCustomer?.customerID === customer.customerID}
          onSelect={onSelect}
          onHover={onHover}
        />
      ))}

      <OrbitControls enableDamping dampingFactor={0.07} minDistance={4} maxDistance={18} />
    </>
  )
}

export function CustomerRiskUniverse3D({
  metrics,
  universe,
  loading,
  limit,
  onLimitChange,
  onNavigateToSimulator,
}: Props) {
  const [riskFilter, setRiskFilter] = useState<'All' | RiskTier>('All')
  const [selectedCustomer, setSelectedCustomer] = useState<UniverseCustomer | null>(null)
  const [hoveredCustomer, setHoveredCustomer] = useState<UniverseCustomer | null>(null)
  const [sceneKey, setSceneKey] = useState(0)

  const filteredCustomers = useMemo(() => {
    if (!universe) return []
    if (riskFilter === 'All') return universe.customers
    return universe.customers.filter((c) => c.risk_tier === riskFilter)
  }, [universe, riskFilter])

  const tierCounts = useMemo(() => {
    const counts = { High: 0, Medium: 0, Low: 0 }
    if (!universe) return counts
    for (const c of universe.customers) {
      counts[c.risk_tier] += 1
    }
    return counts
  }, [universe])

  const activeCustomer = selectedCustomer ?? filteredCustomers[0] ?? null

  const fallback2D = (
    <div className="h-[460px] w-full rounded-xl border border-borderWarm bg-ivory p-4">
      <div className="mb-2 text-xs text-slateWarm">
        2D Tenure vs. Churn Probability projection (WebGL fallback)
      </div>
      <ResponsiveContainer width="100%" height="92%">
        <ScatterChart margin={{ top: 10, right: 20, bottom: 20, left: 0 }}>
          <XAxis type="number" dataKey="tenure" name="Tenure (mo)" stroke="#6E6259" fontSize={12} />
          <YAxis
            type="number"
            dataKey="churn_probability"
            name="Churn Prob"
            domain={[0, 1]}
            tickFormatter={(v) => `${Math.round(v * 100)}%`}
            stroke="#6E6259"
            fontSize={12}
          />
          <ZAxis type="number" dataKey="MonthlyCharges" range={[40, 160]} />
          <Tooltip
            cursor={{ strokeDasharray: '3 3' }}
            formatter={(val: number, name: string) =>
              name === 'Churn Prob' ? `${(val * 100).toFixed(1)}%` : val
            }
          />
          <Scatter data={filteredCustomers} onClick={(entry) => setSelectedCustomer(entry)}>
            {filteredCustomers.map((entry) => (
              <Cell key={entry.customerID} fill={RISK_COLORS[entry.risk_tier]} />
            ))}
          </Scatter>
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  )

  return (
    <div className="space-y-6">
      {/* KPI Row */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
          <div className="text-xs font-medium uppercase tracking-wide text-slateWarm">Test ROC-AUC</div>
          <div className="mt-1 font-serif text-2xl font-semibold text-espresso">
            {metrics ? metrics.roc_auc.toFixed(4) : '—'}
          </div>
          <div className="mt-1 text-xs text-slateWarm">
            {metrics ? metrics.selected_model : 'Loading model...'}
          </div>
        </div>

        <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
          <div className="text-xs font-medium uppercase tracking-wide text-slateWarm">Test PR-AUC</div>
          <div className="mt-1 font-serif text-2xl font-semibold text-espresso">
            {metrics ? metrics.pr_auc.toFixed(4) : '—'}
          </div>
          <div className="mt-1 text-xs text-slateWarm">Precision-Recall AUC</div>
        </div>

        <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
          <div className="text-xs font-medium uppercase tracking-wide text-slateWarm">Recall @ Threshold</div>
          <div className="mt-1 font-serif text-2xl font-semibold text-espresso">
            {metrics ? `${(metrics.recall * 100).toFixed(1)}%` : '—'}
          </div>
          <div className="mt-1 text-xs text-slateWarm">
            Precision: {metrics ? `${(metrics.precision * 100).toFixed(1)}%` : '—'}
          </div>
        </div>

        <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
          <div className="text-xs font-medium uppercase tracking-wide text-slateWarm">Optimal Threshold</div>
          <div className="mt-1 font-serif text-2xl font-semibold text-mocha">
            {metrics ? metrics.optimal_threshold.toFixed(2) : '—'}
          </div>
          <div className="mt-1 text-xs text-slateWarm">$65 miss vs. $15 offer</div>
        </div>

        <div className="col-span-2 rounded-xl border border-borderWarm bg-white p-4 shadow-warm lg:col-span-1">
          <div className="text-xs font-medium uppercase tracking-wide text-slateWarm">Test Set Net Benefit</div>
          <div className="mt-1 font-serif text-2xl font-semibold text-sage">
            {metrics ? `$${metrics.cost_summary.net_benefit.toLocaleString()}` : '—'}
          </div>
          <div className="mt-1 text-xs text-slateWarm">Saved vs. no intervention</div>
        </div>
      </div>

      {/* Main 3D Scene + Inspector */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm xl:col-span-8">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-xl font-semibold text-espresso">3D Customer Risk Universe</h2>
              <p className="text-xs text-slateWarm">
                Drag to orbit, scroll to zoom, and click any customer orb to inspect real model drivers.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {(['All', 'High', 'Medium', 'Low'] as const).map((tier) => (
                <button
                  key={tier}
                  onClick={() => setRiskFilter(tier)}
                  className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                    riskFilter === tier
                      ? 'border-mocha bg-mocha text-white'
                      : 'border-borderWarm bg-ivory text-espresso hover:bg-sand'
                  }`}
                >
                  {tier}
                  {tier !== 'All' ? ` (${tierCounts[tier]})` : ` (${universe?.count ?? 0})`}
                </button>
              ))}

              <select
                aria-label="Sample size"
                value={limit}
                onChange={(e) => onLimitChange(Number(e.target.value))}
                className="rounded-lg border border-borderWarm bg-ivory px-2.5 py-1 text-xs text-espresso focus:border-mocha focus:outline-none"
              >
                <option value={150}>150 customers</option>
                <option value={250}>250 customers</option>
                <option value={400}>400 customers</option>
                <option value={600}>600 customers</option>
              </select>

              <button
                type="button"
                onClick={() => setSceneKey((k) => k + 1)}
                title="Reset camera view"
                className="inline-flex items-center gap-1 rounded-lg border border-borderWarm bg-ivory px-2.5 py-1 text-xs text-espresso hover:bg-sand"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </button>
            </div>
          </div>

          {loading || !universe ? (
            <div className="flex h-[460px] items-center justify-center rounded-xl border border-borderWarm bg-ivory text-sm text-slateWarm">
              Loading 3D customer universe from FastAPI...
            </div>
          ) : (
            <WebGLErrorBoundary fallback={fallback2D}>
              <div className="h-[460px] w-full overflow-hidden rounded-xl border border-borderWarm bg-ivory">
                <Canvas key={sceneKey} camera={{ position: [7.2, 5.2, 7.6], fov: 44 }} dpr={[1, 2]}>
                  <RiskUniverseScene
                    customers={filteredCustomers}
                    optimalThreshold={universe.optimal_threshold}
                    selectedCustomer={activeCustomer}
                    hoveredCustomer={hoveredCustomer}
                    onSelect={setSelectedCustomer}
                    onHover={setHoveredCustomer}
                  />
                </Canvas>
              </div>
            </WebGLErrorBoundary>
          )}

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slateWarm">
            <div className="flex items-center gap-4">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-sage" /> Low Risk
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-amberWarm" /> Medium Risk
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-crimsonSoft" /> High Risk
              </span>
            </div>
            <span>Axes: X = Tenure · Y = Churn Probability · Z = Monthly Charges</span>
          </div>
        </div>

        {/* Selected Customer Inspector */}
        <div className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm xl:col-span-4">
          <div className="flex items-center justify-between border-b border-borderWarm pb-3">
            <div>
              <div className="text-xs uppercase tracking-wide text-slateWarm">Selected Customer</div>
              <h3 className="text-lg font-semibold text-espresso">
                {activeCustomer ? activeCustomer.customerID : 'None selected'}
              </h3>
            </div>
            {activeCustomer && (
              <span
                className="rounded-full px-3 py-1 text-xs font-semibold text-white"
                style={{ backgroundColor: RISK_COLORS[activeCustomer.risk_tier] }}
              >
                {activeCustomer.risk_tier} Risk
              </span>
            )}
          </div>

          {activeCustomer ? (
            <div className="mt-4 space-y-4">
              <div className="grid grid-cols-2 gap-3 rounded-xl bg-ivory p-3">
                <div>
                  <div className="text-[11px] text-slateWarm">Predicted Churn</div>
                  <div className="text-xl font-semibold text-espresso">
                    {(activeCustomer.churn_probability * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-slateWarm">Actual Label (CSV)</div>
                  <div className="text-xl font-semibold text-espresso">
                    {activeCustomer.actual_churn || '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-slateWarm">Tenure</div>
                  <div className="text-sm font-medium text-espresso">{activeCustomer.tenure} months</div>
                </div>
                <div>
                  <div className="text-[11px] text-slateWarm">Monthly / Total</div>
                  <div className="text-sm font-medium text-espresso">
                    ${activeCustomer.MonthlyCharges.toFixed(2)} / ${activeCustomer.TotalCharges.toFixed(0)}
                  </div>
                </div>
              </div>

              <div className="space-y-1 text-xs text-slateWarm">
                <div>
                  <strong className="text-espresso">Contract:</strong> {activeCustomer.Contract}
                </div>
                <div>
                  <strong className="text-espresso">Internet:</strong> {activeCustomer.InternetService}
                </div>
                <div>
                  <strong className="text-espresso">Payment:</strong> {activeCustomer.PaymentMethod}
                </div>
              </div>

              <div>
                <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slateWarm">
                  <Sparkles className="h-3.5 w-3.5 text-mocha" />
                  Top 3 SHAP Drivers
                </div>
                <div className="space-y-2">
                  {activeCustomer.top_drivers.map((drv) => (
                    <div key={drv.feature} className="rounded-lg border border-borderWarm bg-ivory px-3 py-2 text-xs">
                      <div className="flex items-center justify-between font-medium text-espresso">
                        <span>{drv.label}</span>
                        <span
                          className={
                            drv.shap_value >= 0 ? 'font-semibold text-crimsonSoft' : 'font-semibold text-sage'
                          }
                        >
                          {drv.shap_value >= 0 ? '+' : ''}
                          {drv.shap_value.toFixed(3)}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-xl border border-borderWarm bg-sand/60 p-3 text-xs text-espresso">
                <div className="font-semibold text-mocha">Recommended Retention Action</div>
                <p className="mt-1 leading-relaxed text-slateWarm">{activeCustomer.recommended_action}</p>
              </div>

              {onNavigateToSimulator && (
                <button
                  type="button"
                  onClick={() => onNavigateToSimulator(activeCustomer)}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-mocha px-4 py-2.5 text-xs font-semibold text-white transition hover:opacity-90"
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  Inspect &amp; Simulate in What-If View
                </button>
              )}
            </div>
          ) : (
            <p className="mt-6 text-sm text-slateWarm">Click a point in the 3D scene to inspect details.</p>
          )}
        </div>
      </div>
    </div>
  )
}
