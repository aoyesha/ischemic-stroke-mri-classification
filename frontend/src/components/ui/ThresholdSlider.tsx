import { useId } from 'react'
import type { ChangeEvent } from 'react'

export type ThresholdMode = 'default' | 'f1' | 'custom'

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

const modes: { mode: ThresholdMode; label: string }[] = [
  { mode: 'default', label: 'Default' },
  { mode: 'f1', label: 'F1-Optimized' },
]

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
  const sliderId = useId()

  function handleChange(event: ChangeEvent<HTMLInputElement>) {
    onChange(Number(event.target.value))
  }

  return (
    <div className="space-y-stack-md">
      <div className="flex items-center justify-between gap-stack-md">
        <label
          htmlFor={sliderId}
          className="text-sm font-medium text-on-surface"
        >
          {label}
        </label>

        <span className="font-mono text-sm text-on-surface-variant">
          {value.toFixed(2)}
        </span>
      </div>

      <input
        id={sliderId}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={handleChange}
        className="w-full accent-medical-blue"
      />

      <div className="grid grid-cols-2 rounded border border-stroke bg-table-header p-1">
        {modes.map(({ mode: optionMode, label: optionLabel }) => (
          <button
            key={optionMode}
            type="button"
            aria-pressed={mode === optionMode}
            onClick={() => onModeChange(optionMode)}
            className={`threshold-mode-button rounded px-3 py-2 text-center text-sm font-medium ${
              mode === optionMode
                ? 'threshold-mode-active bg-surface text-on-surface shadow-sm'
                : 'threshold-mode-inactive text-on-surface-variant'
            }`}
          >
            {optionLabel}
          </button>
        ))}
      </div>
    </div>
  )
}
