import type { APIRoute } from 'astro';
import { document, pages, slug } from '../../agent-docs';

export async function getStaticPaths() {
  return (await pages()).map(page => ({ params: { slug: slug(page) || undefined }, props: { page } }));
}

export const GET: APIRoute = ({ props }) => document([props.page]);
