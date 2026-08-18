import type { ChangeEvent } from 'react'

type ThresholdMode = 'default' | 'f1'

type ThresholdSliderProps = {
  value: number
  onChange: (value: number) => void
  mode: ThresholdMode
  onModeChange: (mode: ThresholdMode) => void
  min?: number
  max?: number
  step?: number
  label?: string
}

export function ThresholdSlider({
  value,
  onChange,
  mode,
  onModeChange,
  min = 0,
  max = 1,
  step = 0.01,
  label = 'Decision threshold',
}: ThresholdSliderProps) {
  function handleChange(event: ChangeEvent<HTMLInputElement>) {
    onChange(Number(event.target.value))
  }

  return (
    <div className="space-y-stack-md">
      <div className="flex items-center justify-between gap-stack-md">
        <label
          htmlFor="threshold-slider"
          className="text-sm font-medium text-on-surface"
        >
          {label}
        </label>

        <span className="font-mono text-sm text-on-surface-variant">
          {value.toFixed(2)}
        </span>
      </div>

      <input
        id="threshold-slider"
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={handleChange}
        className="w-full accent-medical-blue"
      />

      <div className="inline-flex rounded border border-stroke bg-table-header p-1">
        <button
          type="button"
          onClick={() => onModeChange('default')}
          className={`rounded px-3 py-2 text-sm font-medium ${
            mode === 'default'
              ? 'bg-surface text-on-surface shadow-sm'
              : 'text-on-surface-variant'
          }`}
        >
          Default
        </button>

        <button
          type="button"
          onClick={() => onModeChange('f1')}
          className={`rounded px-3 py-2 text-sm font-medium ${
            mode === 'f1'
              ? 'bg-surface text-on-surface shadow-sm'
              : 'text-on-surface-variant'
          }`}
        >
          F1-Optimized
        </button>
      </div>
    </div>
  )
}