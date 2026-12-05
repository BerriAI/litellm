from typing import Final

from litellm.proxy.common_utils.banner import LITELLM_BANNER
from litellm.proxy.common_utils.html_forms.cli_sso_branding import DEFAULT_CLI_SSO_BRANDING, CliSsoBranding


def render_cli_sso_success_page(*, branding: CliSsoBranding = DEFAULT_CLI_SSO_BRANDING) -> str:
    """
    Renders the CLI SSO authentication success page with minimal styling

    Returns:
        str: HTML content for the success page
    """

    logo: Final = branding.logo_html
    name: Final = branding.name_html
    banner: Final = f'<div class="banner">{LITELLM_BANNER}</div>' if not (branding.platform_name or logo) else ""
    html_content: Final = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>CLI Authentication Successful - {name}</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <meta name="referrer" content="no-referrer">
        {branding.favicon_html}
        <style>
            body {{
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
                background-color: #f8fafc;
                margin: 0;
                padding: 20px;
                display: flex;
                justify-content: center;
                align-items: center;
                min-height: 100vh;
                color: #1e293b;
            }}

            .container {{
                background-color: #fff;
                padding: 40px;
                border-radius: 8px;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
                width: 450px;
                max-width: 100%;
                text-align: center;
            }}
            
            .logo-container {{
                margin-bottom: 20px;
            }}
            
            .logo {{
                font-size: 24px;
                font-weight: 600;
                color: #1e293b;
                overflow-wrap: anywhere;
            }}
            .cli-brand-logo {{
                display: block;
                max-width: 100%;
                max-height: 48px;
                margin: 0 auto 8px;
            }}
            
            h1 {{
                margin: 0 0 10px;
                color: #1e293b;
                font-size: 28px;
                font-weight: 600;
            }}
            
            .subtitle {{
                color: #64748b;
                margin: 0 0 30px;
                font-size: 16px;
            }}

            .banner {{
                background-color: #f8fafc;
                color: #334155;
                font-family: 'Courier New', Consolas, monospace;
                font-size: 10px;
                line-height: 1.1;
                white-space: pre;
                padding: 20px;
                border-radius: 6px;
                margin: 20px 0;
                text-align: center;
                border: 1px solid #e2e8f0;
                overflow-x: auto;
            }}

            .success-box {{
                background-color: #f8fafc;
                border-radius: 6px;
                padding: 20px;
                margin-bottom: 30px;
                border: 1px solid #e2e8f0;
            }}
            
            .success-header {{
                display: flex;
                align-items: center;
                justify-content: center;
                margin-bottom: 12px;
                color: #1e293b;
                font-weight: 600;
                font-size: 16px;
            }}
            
            .success-header svg {{
                margin-right: 8px;
            }}
            
            .status {{
                color: #64748b;
                font-size: 14px;
                font-weight: 500;
                padding: 12px;
                background-color: #f8fafc;
                border-radius: 6px;
                border: 1px solid #e2e8f0;
            }}

            @media (prefers-color-scheme: dark) {{
                body {{ background: #0f172a; }}
                .container {{ background: #1e293b; }}
                .logo, h1, .success-header {{ color: #f8fafc; }}
                .subtitle, .banner, .status {{ color: #e2e8f0; }}
                .banner, .success-box, .status {{ background: #0f172a; border-color: #334155; }}
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="logo-container">
                {logo}
                <div class="logo">
                    {name}
                </div>
            </div>
            
            {banner}
            
            <h1>Authentication Successful!</h1>
            <p class="subtitle">Your CLI authentication is complete.</p>
            
            <div class="success-box">
                <div class="success-header">
                    <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M9 12l2 2 4-4"></path>
                        <circle cx="12" cy="12" r="10"></circle>
                    </svg>
                    CLI Authentication Complete
                </div>
            </div>
            
            <div class="status">You can close this window and return to your terminal.</div>
        </div>

        <script>
            window.close();
        </script>
    </body>
    </html>
    """
    return html_content
