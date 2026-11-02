import type { HTMLAttributes, ReactNode } from 'react'
import { Card } from './Card'

type StatTileProps = HTMLAttributes<HTMLDivElement> & {
  value: ReactNode
  label: string
}

export function StatTile({
  value,
  label,
  className = '',
  ...props
}: StatTileProps) {
  return (
    <Card
      className={`p-5 ${className}`}
      {...props}
    >
      <div className="font-mono text-3xl font-medium tabular-nums text-on-surface">
        {value}
      </div>

      <div className="mt-2 text-sm text-on-surface-variant">
        {label}
      </div>
    </Card>
  )
}
