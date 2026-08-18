import type { HTMLAttributes, ReactNode } from 'react'

type CardProps = HTMLAttributes<HTMLDivElement> & {
  children: ReactNode
}

export function Card({
  children,
  className = '',
  ...props
}: CardProps) {
  return (
    <div
      className={`rounded border border-stroke bg-surface shadow-sm ${className}`}
      {...props}
    >
      {children}
    </div>
  )
}