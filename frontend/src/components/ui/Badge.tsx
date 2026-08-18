import type { HTMLAttributes, ReactNode } from 'react'

type BadgeVariant = 'neutral' | 'success' | 'error' | 'info'

type BadgeProps = HTMLAttributes<HTMLSpanElement> & {
  children: ReactNode
  variant?: BadgeVariant
}

const variantClasses: Record<BadgeVariant, string> = {
  neutral: 'bg-table-header text-on-surface-variant',
  success: 'bg-teal text-on-primary',
  error: 'bg-error text-on-error',
  info: 'bg-medical-blue text-on-primary',
}

export function Badge({
  children,
  variant = 'neutral',
  className = '',
  ...props
}: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center rounded px-2 py-1 text-xs font-medium ${variantClasses[variant]} ${className}`}
      {...props}
    >
      {children}
    </span>
  )
}