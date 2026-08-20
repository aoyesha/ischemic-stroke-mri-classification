import { useDatasetSummary } from '../hooks/useDatasetSummary'
import { usePreferredModel } from '../hooks/usePreferredModel'

export function Settings() {
  const [model, setModel] = usePreferredModel()
  const summaryQuery = useDatasetSummary()
  const device = summaryQuery.data?.device

  return (
    <div className="mx-auto max-w-[1040px] space-y-6 pb-4">
      <header className="border-b border-stroke pb-5">
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-secondary">
          Research workspace
        </p>
        <h1 className="mt-2 text-3xl font-semibold tracking-tight text-on-surface">Settings</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-on-surface-variant">
          Choose the classifier used for the current research review and inspect the active
          inference runtime.
        </p>
      </header>

      <section className="rounded-md border border-stroke bg-surface p-5 shadow-sm">
        <div className="border-b border-stroke pb-4">
          <p className="text-xs font-semibold uppercase tracking-[0.16em] text-secondary">
            Model selection
          </p>
          <h2 className="mt-1 text-xl font-semibold tracking-tight text-on-surface">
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
                onClick={() => setModel(value as 'baseline' | 'attention')}
                role="radio"
                type="button"
              >
                {label}
              </button>
            )
          })}
        </div>
      </section>

      <section className="rounded-md border border-stroke bg-surface p-5 shadow-sm">
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-secondary">Runtime</p>
        <div className="mt-3 flex flex-col gap-3 border-t border-stroke pt-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-xl font-semibold tracking-tight text-on-surface">
              Inference device
            </h2>
            <p className="mt-1 text-sm text-on-surface-variant">
              Reported by the running backend service.
            </p>
          </div>
          <p className="w-fit rounded border border-stroke bg-table-header px-4 py-2 font-mono text-sm font-semibold text-on-surface">
            {summaryQuery.isLoading
              ? 'Device: loading…'
              : summaryQuery.isError
                ? 'Device: unavailable'
                : `Device: ${device}`}
          </p>
        </div>
      </section>

      <p className="rounded-md border border-stroke bg-app-bg px-4 py-3 text-sm leading-6 text-on-surface-variant">
        These settings support thesis evaluation and do not provide clinical diagnostic controls.
      </p>
    </div>
  )
}
