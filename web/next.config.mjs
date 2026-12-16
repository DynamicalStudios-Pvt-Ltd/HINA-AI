/** @type {import('next').NextConfig} */
const apiOrigin = (process.env.HINA_API_ORIGIN || 'http://127.0.0.1:8787').replace(/\/$/, '');

const nextConfig = {
  async rewrites() {
    return [
      { source: '/api/:path*', destination: `${apiOrigin}/api/:path*` },
      { source: '/generated/:path*', destination: `${apiOrigin}/generated/:path*` },
      { source: '/assets/:path*', destination: `${apiOrigin}/assets/:path*` },
    ];
  },
};

export default nextConfig;
