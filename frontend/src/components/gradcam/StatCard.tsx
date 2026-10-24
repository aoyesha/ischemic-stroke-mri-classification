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
    <section className="rounded-md border border-stroke bg-surface px-5 py-4 shadow-sm">
      <p className="text-xs font-semibold uppercase tracking-[0.16em] text-on-surface-variant">
        {label}
      </p>
      <div className="mt-3 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <p className="font-mono text-3xl font-semibold tracking-tighter text-on-surface">{value}</p>
        {detail && <p className="text-sm font-medium text-on-surface-variant">{detail}</p>}
      </div>
    </section>
  )
}
