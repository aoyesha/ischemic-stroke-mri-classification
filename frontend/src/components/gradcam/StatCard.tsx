export function StatCard({
  label,
  value,
  detail,
}: {
  label: string
  value: string
  detail?: string
}) {
  return (
    <div className="min-w-0 bg-surface px-5 py-4">
      <p className="text-xs font-semibold normal-case tracking-normal text-on-surface-variant">
        {label}
      </p>
      <div className="mt-3 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <p className="font-mono text-2xl font-medium tabular-nums text-on-surface">{value}</p>
        {detail && <p className="text-sm font-medium text-on-surface-variant">{detail}</p>}
      </div>
    </div>
  )
}
