import type { HTMLAttributes, ReactNode } from 'react'

type ImageViewerProps = HTMLAttributes<HTMLDivElement> & {
  children: ReactNode
  toolbar?: ReactNode
}

export function ImageViewer({
  children,
  toolbar,
  className = '',
  ...props
}: ImageViewerProps) {
  return (
    <div
      className={`relative overflow-hidden rounded bg-navy ${className}`}
      {...props}
    >
      {toolbar && (
        <div className="absolute left-stack-md top-stack-md z-10 rounded bg-navy-tint p-stack-sm text-on-primary shadow-sm">
          {toolbar}
        </div>
      )}

      <div className="flex min-h-full items-center justify-center p-container-padding">
        {children}
      </div>
    </div>
  )
}