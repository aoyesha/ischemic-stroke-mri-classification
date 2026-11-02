import type { HTMLAttributes, ReactNode } from 'react'

type BadgeVariant = 'neutral' | 'success' | 'error' | 'info'

type BadgeProps = HTMLAttributes<HTMLSpanElement> & {
  children: ReactNode
  variant?: BadgeVariant
}

const variantClasses: Record<BadgeVariant, string> = {
  neutral: 'text-on-surface-variant',
  success: 'text-teal',
  error: 'text-error',
  info: 'text-on-surface',
}

export function Badge({
  children,
  variant = 'neutral',
  className = '',
  ...props
}: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center text-xs font-semibold ${variantClasses[variant]} ${className}`}
      {...props}
    >
      {children}
    </span>
  )
}
