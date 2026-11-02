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
      className={`glass-panel rounded-2xl border border-stroke shadow-sm ${className}`}
      {...props}
    >
      {children}
    </div>
  )
}
