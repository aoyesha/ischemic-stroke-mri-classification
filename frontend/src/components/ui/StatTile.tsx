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
      className={`p-container-padding ${className}`}
      {...props}
    >
      <div className="text-4xl font-semibold text-on-surface">
        {value}
      </div>

      <div className="mt-stack-sm text-sm text-on-surface-variant">
        {label}
      </div>
    </Card>
  )
}