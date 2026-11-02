import { useDatasetSummary } from '../hooks/useDatasetSummary'
import { usePreferredModel } from '../hooks/usePreferredModel'

export function Settings() {
  const [model, setModel] = usePreferredModel()
  const summaryQuery = useDatasetSummary()
  const device = summaryQuery.data?.device

  return (
    <div className="mx-auto max-w-[1240px] space-y-8 pb-4">
      <header className="border-b border-stroke pb-5">
        <p className="text-xs font-semibold normal-case tracking-normal text-secondary">
          Research workspace
        </p>
        <h1 className="mt-2 text-3xl font-semibold tracking-normal text-on-surface">Settings</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-on-surface-variant">
          Choose the classifier used for the current research review and inspect the active
          inference runtime.
        </p>
      </header>

      <section className="glass-panel grid overflow-hidden rounded-xl border border-stroke bg-surface lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <div className="p-6 lg:border-r lg:border-stroke">
          <div className="border-b border-stroke pb-4">
            <p className="text-xs font-semibold normal-case tracking-normal text-secondary">
              Model selection
            </p>
            <h2 className="mt-1 text-xl font-semibold tracking-normal text-on-surface">
              Active classifier
            </h2>
            <p className="mt-1 text-sm text-on-surface-variant">
              Only the two trained thesis models are available.
            </p>
          </div>

          <div
            aria-label="Classifier model"
            className="mt-5 grid grid-cols-2 rounded border border-stroke bg-app-bg p-1"
            role="radiogroup"
          >
            {[
              ['baseline', 'Baseline CNN'],
              ['attention', 'Attention-Gated 2D CNN'],
            ].map(([value, label]) => {
              const isSelected = model === value
              return (
                <button
                  aria-checked={isSelected}
                  className={`rounded px-3 py-2.5 text-sm font-semibold transition active:translate-y-px ${
                    isSelected
                      ? 'bg-secondary text-on-secondary shadow-sm'
                      : 'text-on-surface-variant hover:text-on-surface'
                  }`}
                  key={value}
                  onClick={() => {
                    if (isSelected) return
                    setModel(value as 'baseline' | 'attention')
                  }}
                  role="radio"
                  type="button"
                >
                  {label}
                </button>
              )
            })}
          </div>
        </div>

        <div className="border-t border-stroke p-6 lg:border-t-0">
          <p className="text-xs font-semibold normal-case tracking-normal text-secondary">Runtime</p>
          <div className="mt-3 border-t border-stroke pt-4">
            <h2 className="text-xl font-semibold tracking-normal text-on-surface">Inference device</h2>
            <p className="mt-1 text-sm text-on-surface-variant">Reported by the running backend service.</p>
          </div>
          <p className="mt-6 font-mono text-sm font-semibold text-on-surface">
            {summaryQuery.isLoading
              ? 'Device: loading…'
              : summaryQuery.isError
                ? 'Device: unavailable'
                : `Device: ${device}`}
          </p>
        </div>
      </section>

      <p className="border-t border-stroke pt-5 text-sm leading-6 text-on-surface-variant">
        These settings support thesis evaluation and do not provide clinical diagnostic controls.
      </p>
    </div>
  )
}
