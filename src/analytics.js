// Optional PostHog analytics for the webviews, shared by every window.
// Disabled when the build has no VITE_POSTHOG_KEY / VITE_POSTHOG_HOST.
// Core dictation events are tracked from Rust (src-tauri/src/analytics.rs);
// the webviews only report which window was opened.

const key = import.meta.env.VITE_POSTHOG_KEY;
const host = import.meta.env.VITE_POSTHOG_HOST;

// Respect the user's "Share anonymous usage" setting (on by default).
async function analyticsAllowed() {
  try {
    const settings = await window.__TAURI__.core.invoke('get_settings');
    return settings.analytics !== false;
  } catch (_e) {
    return false;
  }
}

if (key && host && (await analyticsAllowed())) {
  try {
    // Official PostHog loader snippet.
    // prettier-ignore
    /* eslint-disable */
    !function(t,e){var o,n,p,r;e.__SV=1,window.posthog=e,e._i=[],e.init=function(i,s,a){function g(t,e){var o=e.split(".");2==o.length&&(t=t[o[0]],e=o[1]),t[e]=function(){t.push([e].concat(Array.prototype.slice.call(arguments,0)))}}(p=t.createElement("script")).type="text/javascript",p.async=!0,p.src=s.api_host.replace(".i.posthog.com","-assets.i.posthog.com")+"/static/array.js",(r=t.getElementsByTagName("script")[0]).parentNode.insertBefore(p,r);var u=e;for(void 0!==a?u=e[a]=[]:a="posthog",u.people=u.people||[],u.toString=function(t){var e="posthog";return"posthog"!==a&&(e+="."+a),t||(e+=" (stub)"),e},u.people.toString=function(){return u.toString(1)+".people (stub)"},o="capture identify alias people.set people.set_once setConfig register register_once unregister opt_out_capturing has_opted_out_capturing opt_in_capturing reset isFeatureEnabled onFeatureFlags getFeatureFlag getFeatureFlagPayload reloadFeatureFlags group updateEarlyAccessFeatureEnrollment getEarlyAccessFeatures getActiveMatchingSurveys getSurveys getNextSurveyStep".split(" "),n=0;n<o.length;n++)g(u,o[n]);e._i.push([i,s,a])},e.__SV=1}(document,window.posthog||[]);
    /* eslint-enable */

    const windowName = window.location.pathname.split('/').pop().replace('.html', '');
    window.posthog.init(key, {
      api_host: host,
      autocapture: false,
      capture_pageview: false,
      disable_session_recording: true,
      persistence: 'localStorage',
      loaded(instance) {
        instance.capture('window_opened', { window: windowName });
      },
    });
  } catch (_e) {
    // Analytics must never break a window.
  }
}
