const IMAGE_DATA_PREFIX = 'data:image/png;base64,'

export function ImagePanel({
  title,
  alt,
  image,
}: {
  title: string
  alt: string
  image?: string | null
}) {
  return (
    <section className="min-w-0">
      <h2 className="mb-3 text-base font-semibold tracking-normal text-on-surface">{title}</h2>
      <div className="aspect-square overflow-hidden rounded border border-outline-variant bg-[#0b1220]">
        {image ? (
          <img
            alt={alt}
            className="h-full w-full object-contain"
            src={`${IMAGE_DATA_PREFIX}${image}`}
          />
        ) : (
          <div className="h-full w-full animate-pulse bg-white/10" role="status" />
        )}
      </div>
    </section>
  )
}
